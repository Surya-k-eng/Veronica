// seed_vs_live_matching.cpp
// Requires: libtorch, OpenCV 4.x, C++17

#include <torch/torch.h>
#include <torch/script.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>
#include <filesystem>
#include <vector>
#include <string>

namespace fs = std::filesystem;

// ─── Configuration ────────────────────────────────────────────────────────
constexpr const char* SEED_IMAGE_PATH   = "seed_images/seed.jpeg";
constexpr int         RESIZE_TO_MAX     = 640;
constexpr int         TARGET_HEIGHT     = 480;
constexpr int         MAX_KEYPOINTS     = 512;
constexpr float       MATCH_THRESHOLD   = 0.85f;
constexpr int         MIN_MATCHES       = 20;
constexpr int         CAMERA_INDEX      = 2;
constexpr double      ANALYSIS_INTERVAL = 6.0;  // seconds

// Paths to scripted (jit) models
const std::string SUPERPOINT_MODEL_PATH = "models/superpoint_jit.pt";
const std::string LIGHTGLUE_MODEL_PATH  = "models/lightglue_superpoint_jit.pt";

// ─── Helper functions ─────────────────────────────────────────────────────
cv::Mat tensor_to_bgr(const torch::Tensor& tensor) {
    // tensor: [1,3,H,W] float32 [0,1]
    auto t = tensor.squeeze(0).permute({1,2,0}).to(torch::kCPU).contiguous();
    cv::Mat mat(t.size(0), t.size(1), CV_32FC3, t.data_ptr<float>());
    cv::Mat img;
    mat.convertTo(img, CV_8UC3, 255.0);
    cv::cvtColor(img, img, cv::COLOR_RGB2BGR);
    return img;
}

torch::Tensor read_image_to_tensor(const std::string& path, torch::Device device) {
    cv::Mat img = cv::imread(path);
    if (img.empty()) {
        throw std::runtime_error("Cannot read image: " + path);
    }
    cv::cvtColor(img, img, cv::COLOR_BGR2RGB);
    cv::Mat f;
    img.convertTo(f, CV_32FC3, 1.0/255.0);

    torch::Tensor tensor = torch::from_blob(f.data, {1, f.rows, f.cols, 3}, torch::kFloat32);
    tensor = tensor.permute({0,3,1,2}).to(device);  // [1,3,H,W]
    return tensor;
}

int main() {
    // ─── Device ───────────────────────────────────────────────────────────────
    torch::Device device(torch::kCPU);
    // torch::Device device(torch::cuda::is_available() ? torch::kCUDA : torch::kCPU);
    std::cout << "Using device: " << device << "\n";

    // ─── Load models ──────────────────────────────────────────────────────────
    torch::jit::script::Module extractor, matcher;
    try {
        extractor = torch::jit::load(SUPERPOINT_MODEL_PATH);
        matcher   = torch::jit::load(LIGHTGLUE_MODEL_PATH);
        extractor.eval();
        matcher.eval();
        extractor.to(device);
        matcher.to(device);
    } catch (const std::exception& e) {
        std::cerr << "Error loading models:\n" << e.what() << "\n";
        return 1;
    }

    // ─── Load seed image ──────────────────────────────────────────────────────
    std::cout << "Loading seed image...\n";
    torch::Tensor seed_tensor;
    try {
        seed_tensor = read_image_to_tensor(SEED_IMAGE_PATH, device);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    torch::NoGradGuard no_grad;
    auto seed_out = extractor.forward({seed_tensor}).toTuple();
    auto seed_feats = seed_out->elements()[0].toGenericDict();  // adapt depending on your scripted output

    std::cout << "Seed keypoints: " << seed_feats["keypoints"].toTensor().size(1) << "\n";

    // Prepare display image (fixed height)
    cv::Mat seed_img = tensor_to_bgr(seed_tensor);
    double aspect_seed = static_cast<double>(seed_img.cols) / seed_img.rows;
    cv::Mat seed_display;
    cv::resize(seed_img, seed_display, cv::Size(static_cast<int>(TARGET_HEIGHT * aspect_seed), TARGET_HEIGHT));

    // ─── Open camera ──────────────────────────────────────────────────────────
    cv::VideoCapture cap(CAMERA_INDEX);
    if (!cap.isOpened()) {
        std::cerr << "Cannot open camera index " << CAMERA_INDEX << "\n";
        return 1;
    }

    cap.set(cv::CAP_PROP_FRAME_WIDTH,  640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);

    std::cout << "Camera opened. Analysis every " << ANALYSIS_INTERVAL << " s. Press 'q' to quit.\n";

    // ─── State variables ──────────────────────────────────────────────────────
    auto last_analysis_time = std::chrono::steady_clock::now() - std::chrono::seconds(static_cast<int>(ANALYSIS_INTERVAL));
    int  last_num_matches   = 0;
    int  last_num_inliers   = 0;
    float last_inlier_ratio = 0.0f;
    float last_fps          = 0.0f;
    int  analysis_frame_cnt = 0;

    torch::Tensor kpts0_last, kpts1_last;

    while (true) {
        cv::Mat frame;
        if (!cap.read(frame)) {
            std::cerr << "Failed to read frame\n";
            break;
        }

        // Resize if needed (for inference)
        cv::Mat frame_small = frame.clone();
        int h = frame.rows, w = frame.cols;
        if (std::max(h, w) > RESIZE_TO_MAX) {
            double scale = static_cast<double>(RESIZE_TO_MAX) / std::max(h, w);
            cv::resize(frame, frame_small, cv::Size(), scale, scale);
        }

        auto now = std::chrono::steady_clock::now();
        auto elapsed = std::chrono::duration<double>(now - last_analysis_time).count();

        // ─── Periodic analysis ────────────────────────────────────────────────
        if (elapsed >= ANALYSIS_INTERVAL) {
            auto t0 = std::chrono::steady_clock::now();

            cv::Mat live_rgb;
            cv::cvtColor(frame_small, live_rgb, cv::COLOR_BGR2RGB);
            cv::Mat live_f;
            live_rgb.convertTo(live_f, CV_32FC3, 1.0/255.0);

            torch::Tensor live_tensor = torch::from_blob(
                live_f.data,
                {1, live_f.rows, live_f.cols, 3},
                torch::kFloat32
            ).permute({0,3,1,2}).to(device);

            // Forward passes
            auto live_out = extractor.forward({live_tensor}).toTuple();
            auto live_feats = live_out->elements()[0].toGenericDict();

            std::vector<torch::jit::IValue> inputs = {seed_feats, live_feats};
            auto pred_out = matcher.forward(inputs).toTuple();
            auto pred = pred_out->elements()[0].toGenericDict();

            auto matches0 = pred["matches0"].toTensor();
            auto valid = matches0.ne(-1);
            auto kpts0 = seed_feats["keypoints"].toTensor().index_select(0, valid.nonzero().squeeze());
            auto idx = matches0.index_select(0, valid.nonzero().squeeze());
            auto kpts1 = live_feats["keypoints"].toTensor().index_select(0, idx);

            last_num_matches = kpts0.size(0);
            kpts0_last = kpts0;
            kpts1_last = kpts1;

            // ─── RANSAC ───────────────────────────────────────────────────────
            last_num_inliers = 0;
            last_inlier_ratio = 0.0f;

            if (last_num_matches >= 8) {
                cv::Mat pts0(last_num_matches, 2, CV_32F, kpts0.data_ptr<float>());
                cv::Mat pts1(last_num_matches, 2, CV_32F, kpts1.data_ptr<float>());

                cv::Mat inlier_mask;
                cv::findHomography(pts1, pts0, inlier_mask, cv::RANSAC, 5.0);

                if (!inlier_mask.empty()) {
                    last_num_inliers = cv::countNonZero(inlier_mask);
                    last_inlier_ratio = last_num_matches > 0 ?
                        static_cast<float>(last_num_inliers) / last_num_matches * 100.0f : 0.0f;
                }
            }

            float conf = last_num_inliers > 0 ? last_inlier_ratio : std::min(80.0f, last_num_matches * 3.0f);

            auto analysis_time_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            last_fps = analysis_time_ms > 0 ? 1000.0f / analysis_time_ms : 0.0f;

            std::cout << "[" << ++analysis_frame_cnt << "] "
                      << "Raw: " << last_num_matches
                      << " | Inliers: " << last_num_inliers
                      << " | Conf: " << conf << "%"
                      << " | " << analysis_time_ms << " ms\n";

            last_analysis_time = now;
        }

        // ─── Visualization ────────────────────────────────────────────────────
        cv::Mat left = seed_display.clone();
        cv::putText(left, "SEED IMAGE", cv::Point(10,30), cv::FONT_HERSHEY_SIMPLEX, 0.9, cv::Scalar(0,255,0), 2);

        double aspect_live = static_cast<double>(frame.cols) / frame.rows;
        int right_w = static_cast<int>(TARGET_HEIGHT * aspect_live);
        cv::Mat right;
        cv::resize(frame, right, cv::Size(right_w, TARGET_HEIGHT));

        cv::Scalar color = (last_num_inliers >= MIN_MATCHES) ?
                           cv::Scalar(0,255,0) : cv::Scalar(0,100,255);

        if (last_num_matches > 0 && kpts0_last.defined()) {
            float scale_x = static_cast<float>(right_w) / frame_small.cols;
            float scale_y = static_cast<float>(TARGET_HEIGHT) / frame_small.rows;

            for (int i = 0; i < last_num_matches; ++i) {
                float x0 = kpts0_last[i][0].item<float>() * scale_x;
                float y0 = kpts0_last[i][1].item<float>() * scale_y;
                float x1 = kpts1_last[i][0].item<float>() * scale_x;
                float y1 = kpts1_last[i][1].item<float>() * scale_y;

                cv::line(right, cv::Point(x0,y0), cv::Point(x1,y1), color, 1);
                cv::circle(right, cv::Point(x0,y0), 3, cv::Scalar(255,0,0), -1);
                cv::circle(right, cv::Point(x1,y1), 3, color, -1);
            }
        }

        double since_last = std::chrono::duration<double>(std::chrono::steady_clock::now() - last_analysis_time).count();

        cv::putText(right, "Raw: " + std::to_string(last_num_matches) +
                    "   Inliers: " + std::to_string(last_num_inliers) + "/" + std::to_string(MIN_MATCHES),
                    cv::Point(10,35), cv::FONT_HERSHEY_SIMPLEX, 0.8, color, 2);

        cv::putText(right, "Conf: " + std::to_string(static_cast<int>(std::round(last_inlier_ratio))) + "%" +
                    "   Analysis FPS: " + std::to_string(static_cast<int>(std::round(last_fps))),
                    cv::Point(10,70), cv::FONT_HERSHEY_SIMPLEX, 0.75, color, 2);

        cv::putText(right, "Last analysis: " + std::to_string(static_cast<int>(since_last)) + "s ago",
                    cv::Point(10,105), cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(220,220,220), 2);

        cv::Mat combined;
        cv::hconcat(left, right, combined);

        cv::imshow("Seed vs Live - analysis every 6s", combined);

        if (cv::waitKey(1) == 'q') break;
    }

    cap.release();
    cv::destroyAllWindows();
    std::cout << "Done.\n";
    return 0;
}