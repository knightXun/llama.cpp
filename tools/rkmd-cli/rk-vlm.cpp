#include "rk-vlm.h"
#include <chrono> 

#define HISTORY true

RK35llm::RK35llm(void)
{
    Info    = false;
    Silence = false;
    ImgVec    = nullptr;

    responseReady_ = false;
}

RK35llm::~RK35llm(void)
{
    if(rknn_app_ctx.input_attrs != nullptr){
        free(rknn_app_ctx.input_attrs);
        rknn_app_ctx.input_attrs = nullptr;
    }
    if(rknn_app_ctx.output_attrs != nullptr){
        free(rknn_app_ctx.output_attrs);
        rknn_app_ctx.output_attrs = nullptr;
    }
    if(rknn_app_ctx.rknn_ctx != 0){
        rknn_destroy(rknn_app_ctx.rknn_ctx);
        rknn_app_ctx.rknn_ctx = 0;
    }
    if(ImgVec!=nullptr){
        delete[] ImgVec;
        ImgVec = nullptr;
    }

}

void RK35llm::DumpTensorAttr(rknn_tensor_attr* attr)
{
    if(!Info) return;
    printf("  index=%d, name=%s, n_dims=%d, dims=[%d, %d, %d, %d], n_elems=%d, size=%d, fmt=%s, type=%s, qnt_type=%s, "
            "zp=%d, scale=%f\n",
            attr->index, attr->name, attr->n_dims, attr->dims[0], attr->dims[1], attr->dims[2], attr->dims[3],
            attr->n_elems, attr->size, get_format_string(attr->fmt), get_type_string(attr->type),
            get_qnt_type_string(attr->qnt_type), attr->zp, attr->scale);
}

cv::Mat RK35llm::Expand2Square(const cv::Mat& img, const cv::Scalar& background_color)
{
    int width = img.cols;
    int height = img.rows;

    if (width == height) {
        return img.clone();
    }

    int size = std::max(width, height);
    cv::Mat result(size, size, img.type(), background_color);

    int x_offset = (size - width) / 2;
    int y_offset = (size - height) / 2;

    cv::Rect roi(x_offset, y_offset, width, height);
    img.copyTo(result(roi));

    return result;
}

int RK35llm::InitImgEnc(const char* model_path)
{
    int ret;
    rknn_context ctx = 0;

    ret = rknn_init(&ctx, (void*)model_path, 0, 0, NULL);
    if (ret < 0) {
        printf("rknn_init fail! ret=%d\n", ret);
        return -1;
    }

    int core_num = 3;
    if(Info) printf("\nused NPU cores %d\n", core_num);
    if (core_num == 1) {
        ret = rknn_set_core_mask(ctx, RKNN_NPU_CORE_0);
    } else if (core_num == 2) {
        ret = rknn_set_core_mask(ctx, RKNN_NPU_CORE_0_1);
    } else if (core_num == 3) {
        ret = rknn_set_core_mask(ctx, RKNN_NPU_CORE_0_1_2);
    } else {
        ret = rknn_set_core_mask(ctx, RKNN_NPU_CORE_AUTO);
    }
    if (ret < 0) {
        printf("rknn_set_core_mask fail! ret=%d\n", ret);
        return -1;
    }

    rknn_input_output_num io_num;
    ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC) {
        printf("rknn_query fail! ret=%d\n", ret);
        return -1;
    }
    if(Info) printf("\nmodel input num: %d, output num: %d\n", io_num.n_input, io_num.n_output);

    if(Info) printf("\nInput tensors:\n");
    rknn_tensor_attr input_attrs[io_num.n_input];
    memset(input_attrs, 0, sizeof(input_attrs));
    for (uint32_t i = 0; i < io_num.n_input; i++) {
        input_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &(input_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            printf("rknn_query fail! ret=%d\n", ret);
            return -1;
        }
        DumpTensorAttr(&(input_attrs[i]));
    }

    if(Info) printf("\nOutput tensors:\n");
    rknn_tensor_attr output_attrs[io_num.n_output];
    memset(output_attrs, 0, sizeof(output_attrs));
    for (uint32_t i = 0; i < io_num.n_output; i++) {
        output_attrs[i].index = i;
        ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &(output_attrs[i]), sizeof(rknn_tensor_attr));
        if (ret != RKNN_SUCC) {
            printf("rknn_query fail! ret=%d\n", ret);
            return -1;
        }
        DumpTensorAttr(&(output_attrs[i]));
    }
    // Set to context
    if(output_attrs[0].dims[0]>1 && output_attrs[0].dims[2]==0){
        rknn_app_ctx.model_image_token = output_attrs[0].dims[0];
        rknn_app_ctx.model_embed_size = output_attrs[0].dims[1];
    }
    else{
        //llm library >= 1.2.2
        rknn_app_ctx.model_image_token = output_attrs[0].dims[1];
        rknn_app_ctx.model_embed_size = output_attrs[0].dims[2];
    }
    rknn_app_ctx.rknn_ctx = ctx;
    rknn_app_ctx.io_num = io_num;
    rknn_app_ctx.input_attrs = (rknn_tensor_attr*)malloc(io_num.n_input * sizeof(rknn_tensor_attr));
    memcpy(rknn_app_ctx.input_attrs, input_attrs, io_num.n_input * sizeof(rknn_tensor_attr));
    rknn_app_ctx.output_attrs = (rknn_tensor_attr*)malloc(io_num.n_output * sizeof(rknn_tensor_attr));
    memcpy(rknn_app_ctx.output_attrs, output_attrs, io_num.n_output * sizeof(rknn_tensor_attr));

    if (input_attrs[0].fmt == RKNN_TENSOR_NCHW) {
        // printf("model is NCHW input fmt\n");
        rknn_app_ctx.model_channel = input_attrs[0].dims[1];
        rknn_app_ctx.model_height  = input_attrs[0].dims[2];
        rknn_app_ctx.model_width   = input_attrs[0].dims[3];
    } else {
        // printf("model is NHWC input fmt\n");
        rknn_app_ctx.model_height  = input_attrs[0].dims[1];
        rknn_app_ctx.model_width   = input_attrs[0].dims[2];
        rknn_app_ctx.model_channel = input_attrs[0].dims[3];
    }
    if(Info) printf("\nModel input height=%d, width=%d, channel=%d\n\n",
        rknn_app_ctx.model_height, rknn_app_ctx.model_width, rknn_app_ctx.model_channel);

    if(ImgVec!=nullptr) delete[] ImgVec;
    ImgVec = new float[rknn_app_ctx.model_image_token * rknn_app_ctx.model_embed_size];

    return 0;
}
//----------------------------------------------------------------------------------------
int RK35llm::RunImgEnc(void)
{
    int ret = 0;
    rknn_input inputs[1];
    rknn_output outputs[1];

    memset(inputs, 0, sizeof(inputs));
    memset(outputs, 0, sizeof(outputs));

    auto t_start = std::chrono::high_resolution_clock::now();

    // Set Input Data
    inputs[0].index = 0;
    inputs[0].type  = RKNN_TENSOR_UINT8;
    inputs[0].fmt   = RKNN_TENSOR_NHWC;
    inputs[0].size  = rknn_app_ctx.model_width * rknn_app_ctx.model_height * rknn_app_ctx.model_channel;
    inputs[0].buf   = resized_img.data;

    ret = rknn_inputs_set(rknn_app_ctx.rknn_ctx, 1, inputs);
    if (ret < 0) {
        printf("rknn_input_set fail! ret=%d\n", ret);
        return -1;
    }

    // Run
    ret = rknn_run(rknn_app_ctx.rknn_ctx, nullptr);
    if (ret < 0) {
        printf("rknn_run fail! ret=%d\n", ret);
        return -1;
    }

    // Get Output
    outputs[0].want_float = 1;
    ret = rknn_outputs_get(rknn_app_ctx.rknn_ctx, 1, outputs, NULL);
    if (ret < 0) {
        printf("rknn_outputs_get fail! ret=%d\n", ret);
        return ret;
    }

    memcpy(ImgVec, outputs[0].buf, outputs[0].size);


    auto t_end = std::chrono::high_resolution_clock::now();
    auto inference_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    
    rknn_outputs_release(rknn_app_ctx.rknn_ctx, 1, outputs);

    printf("[Profile] RunImgEnc Total Time: %.2f ms\n", inference_ms);

    return ret;
}

void RK35llm::SetInfo(bool _Info)
{
    Info = _Info;
}

float* RK35llm::GetImgVec()
{
    return ImgVec;
}


bool RK35llm::LoadModel(const std::string& VLMmodel)
{

    auto ret = InitImgEnc(VLMmodel.c_str());
    if(ret != 0) return false;

    return true;
}

void RK35llm::LoadImage(const cv::Mat& img)
{
    cv::cvtColor(img, img, cv::COLOR_BGR2RGB);

    cv::Scalar background_color(127.5, 127.5, 127.5);
    cv::Mat square_img = Expand2Square(img, background_color);

    size_t image_width = rknn_app_ctx.model_width;
    size_t image_height = rknn_app_ctx.model_height;
    cv::Size new_size(image_width, image_height);
    cv::resize(square_img, resized_img, new_size, 0, 0, cv::INTER_LINEAR);

    int ret = RunImgEnc();
    if (ret != 0) {
        printf("run_imgenc fail! ret=%d\n", ret);
    }
}
