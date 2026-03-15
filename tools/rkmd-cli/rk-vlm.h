#ifndef RKVLM_H
#define RKVLM_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <iostream>
#include <fstream>
#include <chrono>
#include <mutex>
#include <condition_variable>
#include <opencv2/opencv.hpp>
#include "rknn_api.h"

typedef struct {
    rknn_context rknn_ctx;
    rknn_input_output_num io_num;
    rknn_tensor_attr* input_attrs;
    rknn_tensor_attr* output_attrs;
    int model_channel;
    int model_width;
    int model_height;
    int model_image_token;
    int model_embed_size;
} RKLLM_app_context_t;

class RK35llm
{
private:
    bool                Info;
    bool                Silence;
    float*              ImgVec;

    RKLLM_app_context_t rknn_app_ctx;

    bool                responseReady_ = false;
private:
    void        DumpTensorAttr(rknn_tensor_attr* attr);
    int         InitImgEnc(const char* model_path);
    int         RunImgEnc(void);

    cv::Mat     Expand2Square(const cv::Mat& img, const cv::Scalar& background_color = cv::Scalar(127,127,127));

protected:
    cv::Mat resized_img;
public:
    RK35llm();
    virtual ~RK35llm();

    void SetInfo(bool Info);      

    bool LoadModel(const std::string& VLMmodel);
    void LoadImage(const cv::Mat& img);

    float* GetImgVec();
};

#endif // RKVLM_H
