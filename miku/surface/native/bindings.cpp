// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>

std::vector<torch::Tensor> render_cuda(torch::Tensor, torch::Tensor, int64_t, int64_t);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("render", &render_cuda, "Triangle visibility and perspective weights");
}
