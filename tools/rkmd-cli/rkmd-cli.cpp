#include "llama.h"
#include "log.h"
#include "common.h"
#include "rk-vlm.h"
#include "arg.h"
#include "console.h"

#include <clocale>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <iostream>
#include <chrono> 

static void print_usage(int, char ** argv) {
    printf("\nexample usage:\n");
    printf("\n    %s -m model.gguf --rknn vision.rknn -img image.jpg [-n n_predict] [-ngl n_gpu_layers] [-p prompt]\n", argv[0]);
    printf("\n");
}

llama_batch create_text_batch_manual(
    std::vector<llama_token> & tokens, 
    std::vector<llama_pos> & pos, 
    std::vector<int32_t> & n_seq_id,
    std::vector<llama_seq_id *> & seq_ids,
    std::vector<int8_t> & logits,
    std::vector<llama_seq_id> & seq_id_buf,
    llama_pos pos_start) {
    
    int n_tokens = tokens.size();
    for (int i = 0; i < n_tokens; ++i) {
        pos[i] = pos_start + i;
        n_seq_id[i] = 1;
        seq_ids[i] = seq_id_buf.data();
        logits[i] = 0;
    }
    return llama_batch {n_tokens, tokens.data(), nullptr, pos.data(), n_seq_id.data(), seq_ids.data(), logits.data()};
}

llama_batch get_img_batch(float* embd, std::vector<llama_pos>& pos, std::vector<int32_t>& n_seq_id, 
                          std::vector<llama_seq_id *>& seq_ids, std::vector<int8_t>& logits,
                          int offset_pos, int n_tokens=256) {
    for (int i = 0; i < n_tokens; ++i) {
        pos[i] = offset_pos + i;
        n_seq_id[i] = 1;
        logits[i] = 0;
    }
    return llama_batch {n_tokens, nullptr, embd, pos.data(), n_seq_id.data(), seq_ids.data(), logits.data()};
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_MTMD)) {
        return 1;
    }
    common_init();
    
    RK35llm RKLLM;
    RKLLM.SetInfo(false);            

    std::string rknn_path, image_path, model_path;
    std::string prompt = "这是哪里?";
    int ngl = 99, n_predict = 512, n_img_embd = 256;

    {
        int i = 1;
        for (; i < argc; i++) {
            if (strcmp(argv[i], "-m") == 0) model_path = argv[++i];
            else if (strcmp(argv[i], "-n") == 0) n_predict = std::stoi(argv[++i]);
            else if (strcmp(argv[i], "-ngl") == 0) ngl = std::stoi(argv[++i]);
            else if (strcmp(argv[i], "--rknn") == 0) rknn_path = argv[++i];
            else if (strcmp(argv[i], "-img") == 0) image_path = argv[++i];
            else if (strcmp(argv[i], "-p") == 0) prompt = argv[++i];
        }
        if (model_path.empty() || rknn_path.empty() || image_path.empty()) { print_usage(argc, argv); return 1; }
    }

    ggml_backend_load_all();
    RKLLM.LoadModel(rknn_path);
    cv::Mat Pic = cv::imread(image_path);
    RKLLM.LoadImage(Pic);
    float* img_embd_data = RKLLM.GetImgVec();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), model_params);
    if (!model) { fprintf(stderr, "Load model failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    // Prompt template
    std::string prefix_str = "<|im_start|>user\n";
    std::string suffix_str = "\n" + prompt + "\n<|im_start|>assistant\n";

    std::vector<llama_token> tokens_prefix, tokens_suffix;
    {
        int n = -llama_tokenize(vocab, prefix_str.c_str(), prefix_str.size(), NULL, 0, true, true);
        tokens_prefix.resize(n);
        llama_tokenize(vocab, prefix_str.c_str(), prefix_str.size(), tokens_prefix.data(), tokens_prefix.size(), true, true);
    }
    {
        int n = -llama_tokenize(vocab, suffix_str.c_str(), suffix_str.size(), NULL, 0, true, true);
        tokens_suffix.resize(n);
        llama_tokenize(vocab, suffix_str.c_str(), suffix_str.size(), tokens_suffix.data(), tokens_suffix.size(), true, true);
    }

    const int n_prefix = tokens_prefix.size();
    const int n_suffix = tokens_suffix.size();
    const int n_max_tokens = std::max(std::max(n_prefix, n_img_embd), n_suffix);
    const int n_total_ctx = n_prefix + n_img_embd + n_suffix + n_predict;
    
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = n_total_ctx;
    ctx_params.n_batch = 2048;
    ctx_params.no_perf = false;
    llama_context * ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) { fprintf(stderr, "Init ctx failed\n"); return 1; }

    std::vector<llama_pos>      buf_pos(2048);
    std::vector<int32_t>        buf_n_seq_id(2048);
    std::vector<llama_seq_id>   buf_seq_id_0 = {0};
    std::vector<llama_seq_id *> buf_seq_ids(2048, buf_seq_id_0.data());
    std::vector<int8_t>         buf_logits(2048);
    for (int i = 0; i < 2048; ++i) buf_seq_ids[i] = buf_seq_id_0.data();

    auto sparams = llama_sampler_chain_default_params();
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    int current_pos = 0;
    

    auto t_start = std::chrono::high_resolution_clock::now();
    // 1. Prefix
    if (n_prefix > 0) {
        llama_batch batch_p = create_text_batch_manual(tokens_prefix, buf_pos, buf_n_seq_id, buf_seq_ids, buf_logits, buf_seq_id_0, current_pos);
        if (llama_decode(ctx, batch_p)) { fprintf(stderr, "Decode prefix failed\n"); return 1; }
        current_pos += n_prefix;
    }

    // 2. Image
    llama_batch batch_img = get_img_batch(img_embd_data, buf_pos, buf_n_seq_id, buf_seq_ids, buf_logits, current_pos, n_img_embd);
    if (llama_decode(ctx, batch_img)) { fprintf(stderr, "Decode image failed\n"); return 1; }
    current_pos += n_img_embd;

    // 3. Suffix
    llama_batch batch_s = create_text_batch_manual(tokens_suffix, buf_pos, buf_n_seq_id, buf_seq_ids, buf_logits, buf_seq_id_0, current_pos);
    if (n_suffix > 0) {
        buf_logits[n_suffix - 1] = 1; 
    }
    if (llama_decode(ctx, batch_s)) { fprintf(stderr, "Decode suffix failed\n"); return 1; }
    current_pos += n_suffix;

    printf("Output: ");
    fflush(stdout);
    
    int n_decode = 0;
    for (int i = 0; i < n_predict; ++i) {
        llama_token new_token_id = llama_sampler_sample(smpl, ctx, -1);

        if (llama_vocab_is_eog(vocab, new_token_id)) {
            break;
        }

        char buf[128];
        int n = llama_token_to_piece(vocab, new_token_id, buf, sizeof(buf), 0, true);
        if (n > 0) {
            printf("%s", std::string(buf, n).c_str());
            fflush(stdout);
        }

        llama_token single_token = new_token_id;
        buf_pos[0] = current_pos;
        buf_n_seq_id[0] = 1;
        buf_logits[0] = 1; 
        
        llama_batch batch_next = {
            1,
            &single_token,
            nullptr,
            buf_pos.data(),
            buf_n_seq_id.data(),
            buf_seq_ids.data(),
            buf_logits.data()
        };

        if (llama_decode(ctx, batch_next)) {
            break;
        }

        current_pos++;
        n_decode++;
    }

    printf("\n");

    auto t_end = std::chrono::high_resolution_clock::now();
    auto inference_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    printf("[Profile] Inference Total Time: %.2f ms\n", inference_ms);

    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);

    return 0;
}