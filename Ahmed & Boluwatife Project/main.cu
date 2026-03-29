/***************************************************************
 * Video UnScrambler – Jetson Nano CUDA Implementation
 *
 * Project context:
 * ----------------
 * In the "Video UnScrambler" lab, each frame of the video is
 * scrambled by permuting its image lines using the formula:
 *
 *   scrambledLine = (r + (2*s + 1) * originalLine) mod blockSize
 *
 * where:
 *   - r and s are secret key parameters
 *   - blockSize is a power of 2 (2^k) used on blocks of lines
 *   - when height is not a power of 2, the frame is split into
 *     several power-of-two blocks + a leftover
 *
 * Our job:
 * --------
 * 1. For the first frame:
 *    - Find the best key (r, s) that "unscrambles" the lines.
 *    - Use a smoothness score: consecutive lines of a natural
 *      image are similar; random permutations are not.
 *
 *    We do it in two stages:
 *      * Coarse GPU search:
 *         - Evaluate ALL keys (r,s) on the top rows only,
 *           with sparse horizontal sampling.
 *         - Very fast, aims to classify keys as "good/bad".
 *
 *      * Fine GPU search:
 *         - Take the best TOP_K_REFINE candidates from coarse.
 *         - Re-evaluate them with full frame, full width.
 *         - Select the true best key (r_best, s_best).
 *
 * 2. Once (r_best, s_best) is found:
 *    - Build a permutation "permScr2Clean" on CPU where:
 *          permScr2Clean[scrRow] = cleanRow
 *      meaning: which clean line index corresponds to each
 *               scrambled row index.
 *    - Use a CUDA kernel to apply this permutation to EVERY
 *      frame of the video (BGR color) and output video.
 *
 * GPU usage summary:
 * ------------------
 * - Two scoring kernels (coarse/fine) work on grayscale image.
 * - One unscramble kernel applies the final permutation
 *   to color frames.
 *
 ***************************************************************/

#include <iostream>
#include <vector>
#include <limits>
#include <algorithm>

#include <opencv2/opencv.hpp>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

using namespace std;
using namespace cv;

// ------------------------------------------------------------
// CUDA error check macro
// ------------------------------------------------------------
// This macro wraps CUDA function calls. If a call fails, it prints
// the error message and line number, then returns -1 from main.
#define CUDA_CHECK(call)                                             \
    do {                                                             \
        cudaError_t err__ = (call);                                  \
        if (err__ != cudaSuccess) {                                  \
            cerr << "CUDA Error: " << cudaGetErrorString(err__)      \
                 << " at line " << __LINE__ << endl;                 \
            return -1;                                               \
        }                                                            \
    } while (0)

// ------------------------------------------------------------
// Global constants: key space + scoring parameters
// ------------------------------------------------------------

// r can be in [0, 255]
static const int NUM_R    = 256;
// s can be in [0, 127]
static const int NUM_S    = 128;
// Total number of keys (r, s) to search
static const int NUM_KEYS = NUM_R * NUM_S; // 32768 keys

// Coarse search tuning for Jetson Nano:
// We process keys by batches on GPU to reduce memory usage.
static const int KEYS_PER_BATCH = 512;   // number of keys per GPU batch

// When scoring smoothness, we do not check every pixel horizontally:
// we step by SCORE_X_STEP pixels to save computations.
static const int SCORE_X_STEP   = 10;    // horizontal sampling step

// We do not need to score the full height in coarse phase; top rows
// are sufficient to see structure (faces, shapes).
static const int MAX_USED_ROWS  = 200;   // top rows used for coarse scoring

// After coarse search, we fully refine only a small subset of keys.
// This keeps second phase fast.
static const int TOP_K_REFINE   = 100;   // number of keys for fine pass

// ------------------------------------------------------------
// Helper functions (host & device)
// ------------------------------------------------------------

/**
 * Scrambling formula from assignment:
 *
 *   newLine = (r + (2*s + 1) * oldLine) mod size
 *
 * Here:
 *   - id   : original line index (0..size-1)
 *   - size : blockSize (power-of-two block)
 *   - r,s  : key parameters
 */
__host__ __device__
static inline int scrambledId(int id, int size, int r, int s)
{
    return (r + (2 * s + 1) * id) % size;
}

/**
 * Device-side mapping: from a "clean" (unscrambled) line index
 *   -> to the scrambled line index.
 *
 * The scrambling is applied in blocks of power-of-two sizes.
 * The frame is decomposed as:
 *   [2^k block] [2^m block] ... [possibly leftover 1 line]
 *
 * cleanToScrambledRow() implements the same logic as CPU version
 * but runs on the GPU.
 */
__device__
static inline int cleanToScrambledRow(int clean, int height, int r, int s)
{
    int offset    = 0;       // beginning of current block in the full frame
    int remaining = height;  // how many lines are left to allocate into blocks

    while (remaining > 1) {
        // Largest power-of-two <= remaining
        int blockSize = 1;
        while (blockSize * 2 <= remaining)
            blockSize *= 2;

        // Check if "clean" belongs to this block
        if (clean >= offset && clean < offset + blockSize) {
            int localIdx = clean - offset;                       // local index in block [0..blockSize-1]
            int scrLocal = scrambledId(localIdx, blockSize, r, s); // local scrambled index
            return offset + scrLocal;                            // convert back to full frame index
        }

        // Otherwise skip this block and continue with the remaining lines
        offset    += blockSize;
        remaining -= blockSize;
    }

    // Last leftover line (if any, when height not multiple of power of 2):
    // it remains unchanged by scrambling.
    return clean;
}

/**
 * Host-side permutation builder for one key (r, s).
 *
 * We need:
 *   permScr2Clean[scrRow] = cleanRow
 *
 * That is: for each SCRAMBLED row index, what is the CLEAN row index?
 *
 * We proceed by:
 *   - Decomposing the height into power-of-two blocks.
 *   - For each block:
 *       i = local clean index
 *       newPos = scrambledId(i, blockSize, r, s)  // local scrambled index
 *       tmp[newPos] = offset + i                  // global clean index
 *   - Then we copy these values into the global perm array.
 */
static vector<int> generatePermutationCPU(int height, int r, int s)
{
    vector<int> perm(height);
    for (int i = 0; i < height; ++i)
        perm[i] = i;   // initialize with identity (not strictly needed)

    int offset    = 0;       // start index of current block
    int remaining = height;  // remaining lines to process

    while (remaining > 1) {
        // Largest power-of-two <= remaining
        int blockSize = 1;
        while (blockSize * 2 <= remaining)
            blockSize *= 2;

        // tmp will hold perm for this block, indexed by scrambled local index
        vector<int> tmp(blockSize);

        // Build local mapping: clean -> scrambled inside the block
        for (int i = 0; i < blockSize; ++i) {
            int newPos = scrambledId(i, blockSize, r, s);
            tmp[newPos] = offset + i;      // global clean line index
        }

        // Copy from tmp into global permutation array
        for (int i = 0; i < blockSize; ++i)
            perm[offset + i] = tmp[i];

        offset    += blockSize;
        remaining -= blockSize;
    }

    // If one line remains (remaining == 1), it stays in place.

    return perm;
}

// ------------------------------------------------------------
// GPU kernels
// ------------------------------------------------------------

/**
 * Coarse scoring kernel:
 *
 * Goal:
 * -----
 * Evaluate a "smoothness score" for each key (r, s) over the top
 * 'usedHeight' lines of the grayscale image. Consecutive clean lines
 * should be similar, but in the scrambled frame they are out of order.
 *
 * Method:
 * -------
 * - Each CUDA block handles ONE key in the batch.
 * - Threads in the block cooperate: each thread accumulates a partial
 *   sum over some rows, then we use a shared-memory reduction.
 * - Score for a key = sum over (clean row y, clean row y+1) and sampled
 *   columns x of (I[rowScr1][x] - I[rowScr2][x])^2, where rowScr1 and
 *   rowScr2 are scrambled indices for clean y and y+1.
 *
 * Inputs:
 *   imgGray     : pointer to grayscale image on GPU
 *   width       : frame width in pixels
 *   pitchBytes  : row stride in bytes for grayscale Mat
 *   height      : frame height in pixels
 *   usedHeight  : how many top rows to use for coarse scoring
 *   scores      : global array of float scores, indexed by key index
 *   baseKeyIdx  : offset key index for this batch
 */
__global__
void scoreKeysBatchCoarseKernel(const unsigned char* imgGray,
                                int width,
                                int pitchBytes,
                                int height,
                                int usedHeight,
                                float* scores,
                                int baseKeyIdx)
{
    // local key index within this batch
    int localKeyIdx  = blockIdx.x;
    // absolute key index in full key space [0..NUM_KEYS-1]
    int globalKeyIdx = baseKeyIdx + localKeyIdx;
    if (globalKeyIdx >= NUM_KEYS)
        return;

    // Decode r, s from key index
    int r = globalKeyIdx / NUM_S;
    int s = globalKeyIdx % NUM_S;

    float localSum = 0.0f;

    // Each thread processes multiple rows: y = threadIdx.x, threadIdx.x + blockDim.x, ...
    for (int y = threadIdx.x; y < usedHeight - 1; y += blockDim.x) {
        // Clean rows are y and y+1 (desired order)
        int rowClean1 = y;
        int rowClean2 = y + 1;

        // Map clean row indices -> scrambled row indices using device function
        int rowScr1 = cleanToScrambledRow(rowClean1, height, r, s);
        int rowScr2 = cleanToScrambledRow(rowClean2, height, r, s);

        // Pointers to start of those rows
        const unsigned char* line1 = imgGray + rowScr1 * pitchBytes;
        const unsigned char* line2 = imgGray + rowScr2 * pitchBytes;

        // Sample columns with step SCORE_X_STEP for speed
        for (int x = 0; x < width; x += SCORE_X_STEP) {
            float diff = float(line1[x]) - float(line2[x]);
            localSum += diff * diff;
        }
    }

    // Shared-memory reduction inside block for this key
    __shared__ float sh[256]; // assume blockDim.x <= 256
    int tid = threadIdx.x;
    sh[tid] = localSum;
    __syncthreads();

    // Standard parallel reduction pattern (sum)
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride)
            sh[tid] += sh[tid + stride];
        __syncthreads();
    }

    // Thread 0 writes final score for this key
    if (tid == 0)
        scores[globalKeyIdx] = sh[0];
}

/**
 * Fine scoring kernel:
 *
 * Goal:
 * -----
 * Re-score the best TOP_K_REFINE keys but now using:
 *   - full frame height (all rows)
 *   - full width (no SCORE_X_STEP)
 *   - double precision for accumulation (double)
 *
 * Each block handles ONE candidate key.
 */
__global__
void scoreKeysFineKernel(const unsigned char* imgGray,
                         int width,
                         int pitchBytes,
                         int height,
                         const int* keyIdxList,
                         int numCandidates,
                         double* fineScores)
{
    int candIdx = blockIdx.x; // candidate index [0..numCandidates-1]
    if (candIdx >= numCandidates)
        return;

    // Lookup the global key index from the candidate list
    int keyIdx = keyIdxList[candIdx];

    // Decode (r, s)
    int r      = keyIdx / NUM_S;
    int s      = keyIdx % NUM_S;

    double localSum = 0.0;

    // Full height, every pixel in width to maximize precision
    for (int y = threadIdx.x; y < height - 1; y += blockDim.x) {
        int rowClean1 = y;
        int rowClean2 = y + 1;

        int rowScr1 = cleanToScrambledRow(rowClean1, height, r, s);
        int rowScr2 = cleanToScrambledRow(rowClean2, height, r, s);

        const unsigned char* line1 = imgGray + rowScr1 * pitchBytes;
        const unsigned char* line2 = imgGray + rowScr2 * pitchBytes;

        for (int x = 0; x < width; ++x) {
            double diff = double(line1[x]) - double(line2[x]);
            localSum += diff * diff;
        }
    }

    // Shared-memory reduction in double precision
    __shared__ double sh[256];
    int tid = threadIdx.x;
    sh[tid] = localSum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride)
            sh[tid] += sh[tid + stride];
        __syncthreads();
    }

    if (tid == 0)
        fineScores[candIdx] = sh[0];
}

/**
 * Unscramble kernel:
 *
 * This kernel takes a color frame (uchar3 BGR) in scrambled order
 * and writes an unscrambled frame using the permutation:
 *
 *   permScr2Clean[scrRow] = cleanRow
 *
 * Each thread processes one pixel (x,y) and moves it to its correct
 * destination row.
 */
__global__
void unscrambleKernel(const uchar3* input,
                      uchar3* output,
                      const int* permScr2Clean,
                      int width,
                      int height,
                      int pitchInPixels,
                      int pitchOutPixels)
{
    // 2D coordinates of pixel to process
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height)
        return;

    // Find the destination row in the clean frame
    int dstRow = permScr2Clean[y];

    // Linear indices in input and output buffers
    int srcIdx = y      * pitchInPixels  + x;
    int dstIdx = dstRow * pitchOutPixels + x;

    // Copy pixel
    output[dstIdx] = input[srcIdx];
}

// ------------------------------------------------------------
// main()
// ------------------------------------------------------------

int main(int argc, char** argv)
{
    // We expect: ./program <scrambled_video_path>
    if (argc < 2) {
        cout << "Usage: " << argv[0] << " <scrambled_video_path>" << endl;
        return -1;
    }

    string inputPath = argv[1];

    // --------------------------------------------------------
    // Step 0: Open video and grab the first frame
    // --------------------------------------------------------
    VideoCapture cap(inputPath);
    if (!cap.isOpened()) {
        cerr << "Error: cannot open video: " << inputPath << endl;
        return -1;
    }

    Mat firstFrame;
    cap >> firstFrame;
    if (firstFrame.empty()) {
        cerr << "Error: video is empty." << endl;
        return -1;
    }

    int H = firstFrame.rows;
    int W = firstFrame.cols;

    cout << "[INFO] First frame size: " << W << " x " << H << endl;

    // Convert first frame to grayscale for key search
    Mat gray;
    cvtColor(firstFrame, gray, COLOR_BGR2GRAY);

    // We do not need more than MAX_USED_ROWS for coarse search
    int usedHeight = min(H, MAX_USED_ROWS);

    // --------------------------------------------------------
    // Upload grayscale first frame to GPU memory
    // --------------------------------------------------------
    size_t grayBytes = gray.step * gray.rows;
    unsigned char* d_gray = nullptr;
    CUDA_CHECK(cudaMalloc(&d_gray, grayBytes));
    CUDA_CHECK(cudaMemcpy(d_gray, gray.data, grayBytes, cudaMemcpyHostToDevice));

    // Reserve GPU buffer for coarse scores (one float per key)
    float* d_scoresCoarse = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scoresCoarse, NUM_KEYS * sizeof(float)));

    // --------------------------------------------------------
    // STEP 1: GPU coarse search for keys (batched)
    // --------------------------------------------------------
    cout << "[STEP 1] GPU coarse key search (batched)..." << endl;
    TickMeter tmSearch;
    tmSearch.start();

    // Each key = 1 block, blocks launched per batch
    dim3 blockScore(256, 1, 1);     // 256 threads per block
    int totalBatches = (NUM_KEYS + KEYS_PER_BATCH - 1) / KEYS_PER_BATCH;

    for (int batch = 0; batch < totalBatches; ++batch) {
        int baseKeyIdx = batch * KEYS_PER_BATCH;
        int batchSize  = min(KEYS_PER_BATCH, NUM_KEYS - baseKeyIdx);

        dim3 gridScore(batchSize, 1, 1);  // one block per key in this batch

        scoreKeysBatchCoarseKernel<<<gridScore, blockScore>>>(
            d_gray,
            W,
            static_cast<int>(gray.step),
            H,
            usedHeight,
            d_scoresCoarse,
            baseKeyIdx
        );
        CUDA_CHECK(cudaGetLastError());
        // We synchronize only once after all batches for performance
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy all coarse scores from device to host
    vector<float> scoresCoarse(NUM_KEYS);
    CUDA_CHECK(cudaMemcpy(scoresCoarse.data(),
                          d_scoresCoarse,
                          NUM_KEYS * sizeof(float),
                          cudaMemcpyDeviceToHost));

    tmSearch.stop();
    cout << "  [INFO] Coarse search GPU time = "
         << tmSearch.getTimeMilli() / 1000.0 << " s" << endl;

    // --------------------------------------------------------
    // STEP 2: Select TOP_K_REFINE candidate keys (CPU) and
    //         launch fine scoring GPU kernel on them
    // --------------------------------------------------------

    // Small struct for (score, keyIdx) pairs
    struct Candidate {
        float score;
        int   keyIdx;
    };

    // Build list of all keys with their coarse scores
    vector<Candidate> cand(NUM_KEYS);
    for (int i = 0; i < NUM_KEYS; ++i) {
        cand[i].score  = scoresCoarse[i];
        cand[i].keyIdx = i;
    }

    // We keep only K best candidates with smallest scores
    int K = min(TOP_K_REFINE, NUM_KEYS);

    // nth_element reorders such that element at position K is the
    // element that would be there in a fully sorted array, but without
    // fully sorting everything (faster).
    nth_element(cand.begin(), cand.begin() + K, cand.end(),
                [](const Candidate& a, const Candidate& b) {
                    return a.score < b.score; // smaller is better
                });
    cand.resize(K);

    // Extract key indices of the top K candidates
    vector<int> candidateKeyIdx(K);
    for (int i = 0; i < K; ++i)
        candidateKeyIdx[i] = cand[i].keyIdx;

    // Copy candidate key indices to GPU
    int* d_keyIdxList = nullptr;
    CUDA_CHECK(cudaMalloc(&d_keyIdxList, K * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_keyIdxList,
                          candidateKeyIdx.data(),
                          K * sizeof(int),
                          cudaMemcpyHostToDevice));

    // --------------------------------------------------------
    // STEP 2 (continued): GPU fine scoring for these K keys
    // --------------------------------------------------------
    cout << "[STEP 2] GPU fine scoring over top " << K << " keys..." << endl;

    // Device buffer to hold fine scores
    double* d_scoresFine = nullptr;
    CUDA_CHECK(cudaMalloc(&d_scoresFine, K * sizeof(double)));

    dim3 gridFine(K, 1, 1);        // one block per candidate
    dim3 blockFine(256, 1, 1);     // 256 threads per block

    scoreKeysFineKernel<<<gridFine, blockFine>>>(
        d_gray,
        W,
        static_cast<int>(gray.step),
        H,
        d_keyIdxList,
        K,
        d_scoresFine
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copy fine scores back to host
    vector<double> scoresFine(K);
    CUDA_CHECK(cudaMemcpy(scoresFine.data(),
                          d_scoresFine,
                          K * sizeof(double),
                          cudaMemcpyDeviceToHost));

    // Find best candidate index (smallest fine score)
    int bestCandIdx = 0;
    double bestFineScore = scoresFine[0];
    for (int i = 1; i < K; ++i) {
        if (scoresFine[i] < bestFineScore) {
            bestFineScore = scoresFine[i];
            bestCandIdx   = i;
        }
    }

    // Decode (r, s) from best candidate
    int bestKeyIdx = candidateKeyIdx[bestCandIdx];
    int bestR      = bestKeyIdx / NUM_S;
    int bestS      = bestKeyIdx % NUM_S;

    cout << "[RESULT] Best key after fine GPU search: r = "
         << bestR << ", s = " << bestS
         << " (fine score = " << bestFineScore << ")" << endl;

    // Free GPU memory used only during search
    cudaFree(d_gray);
    cudaFree(d_scoresCoarse);
    cudaFree(d_keyIdxList);
    cudaFree(d_scoresFine);

    // Quick sanity check
    if (bestR < 0 || bestS < 0) {
        cerr << "ERROR: invalid key found." << endl;
        return -1;
    }

    // --------------------------------------------------------
    // STEP 3: Build final permutation for (bestR, bestS) on CPU
    // --------------------------------------------------------
    cout << "[STEP 3] Building final permutation for best key..." << endl;
    vector<int> permScr2Clean = generatePermutationCPU(H, bestR, bestS);

    // Upload permutation to GPU once; used for all frames
    int* d_perm = nullptr;
    CUDA_CHECK(cudaMalloc(&d_perm, H * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_perm,
                          permScr2Clean.data(),
                          H * sizeof(int),
                          cudaMemcpyHostToDevice));

    // --------------------------------------------------------
    // STEP 4: Prepare GPU frame buffers and video writer
    // --------------------------------------------------------

    // We store color frames as uchar3 (BGR) on GPU
    size_t imgBytes = static_cast<size_t>(W) * H * sizeof(uchar3);
    uchar3 *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in,  imgBytes));
    CUDA_CHECK(cudaMalloc(&d_out, imgBytes));

    // Retrieve FPS from input video; if not valid, default to 25
    double fps = cap.get(CAP_PROP_FPS);
    if (fps <= 0.0)
        fps = 25.0;

    // VideoWriter for the unscrambled output video
    VideoWriter writer("output_clean.avi",
                       VideoWriter::fourcc('M','J','P','G'),
                       fps,
                       Size(W, H));
    if (!writer.isOpened()) {
        cerr << "Error: cannot open output_clean.avi" << endl;
        return -1;
    }

    // --------------------------------------------------------
    // SMALLER PREVIEW WINDOW
    // --------------------------------------------------------
    // Create a normal (resizable) window named "Unscrambled"
    namedWindow("Unscrambled", WINDOW_NORMAL);
    // Resize the preview window to half resolution so it appears smaller
    resizeWindow("Unscrambled", W / 2, H / 2);

    // Buffer for the output frame on CPU side
    Mat outputFrame(H, W, CV_8UC3);

    // CUDA kernel launch configuration for unscrambleKernel
    dim3 block(32, 32);  // 32x32 threads per block
    dim3 grid((W + block.x - 1) / block.x,
              (H + block.y - 1) / block.y);

    // Reset video to first frame so we process from start
    cap.set(CAP_PROP_POS_FRAMES, 0);

    TickMeter tm;               // used for rough FPS estimation
    cout << "[STEP 4] Unscrambling full video on GPU..." << endl;

    int frameCounter = 0;

    // --------------------------------------------------------
    // Main loop: read frame -> upload -> unscramble -> save+show
    // --------------------------------------------------------
    while (true) {
        Mat frame;
        cap >> frame;
        if (frame.empty())
            break; // end of video

        // Ensure frame data is continuous in memory
        if (!frame.isContinuous())
            frame = frame.clone();

        tm.start();

        // Copy scrambled frame to GPU
        CUDA_CHECK(cudaMemcpy(d_in, frame.data, imgBytes,
                              cudaMemcpyHostToDevice));

        // For OpenCV Mat with CV_8UC3 and no padding, pitch == width
        int pitchPixels = W;

        // Launch unscramble kernel
        unscrambleKernel<<<grid, block>>>(
            d_in, d_out, d_perm, W, H, pitchPixels, pitchPixels);
        CUDA_CHECK(cudaGetLastError());

        // Wait for kernel to finish
        CUDA_CHECK(cudaDeviceSynchronize());

        // Copy unscrambled frame back to host
        CUDA_CHECK(cudaMemcpy(outputFrame.data, d_out, imgBytes,
                              cudaMemcpyDeviceToHost));

        tm.stop();

        // Basic FPS estimate from TickMeter (approximate)
        int fpsInt = static_cast<int>(tm.getFPS());

        // Overlay text: FPS + key parameters r, s
        string msg = "FPS: " + to_string(fpsInt) +
                     "  r: " + to_string(bestR) +
                     "  s: " + to_string(bestS);
        putText(outputFrame, msg, Point(30, 50),
                FONT_HERSHEY_SIMPLEX, 1.0,
                Scalar(0, 255, 0), 2);

        // Always write every frame to output video file
        writer.write(outputFrame);

        // Show only every 10th frame in the preview window
        // to keep UI responsive and reduce lag on Jetson.
        if (frameCounter % 10 == 0) {
            imshow("Unscrambled", outputFrame);
            // Press ESC to break
            if (waitKey(1) == 27)
                break;
        }

        frameCounter++;
        // Reset TickMeter after each frame (simple per-frame measure)
        tm.reset();
    }

    // --------------------------------------------------------
    // Cleanup
    // --------------------------------------------------------
    cudaFree(d_perm);
    cudaFree(d_in);
    cudaFree(d_out);

    cout << "[DONE] Video saved to output_clean.avi" << endl;
    return 0;
}
