from .. import ir
from .cpp_template import CppTemplate


# The ordered checks reject NaNs. A passing channel checks all of its values;
# a rejecting channel need only inspect the first block with a violation.
ANCHOR_TEMPLATE = r"""
{{template.header().getvalue()}}
#include <array>

extern "C" {{kernel.def_kernel({"input": X}, {"anchor": A})}}
{
    constexpr int64_t rank = {{X.get_size() | length}};
    const std::array<int64_t, rank> size = {
        {% for d in range(X.get_size() | length) %}{{kernel.size(X, d)}}{% if not loop.last %}, {% endif %}{% endfor %}
    };
    const std::array<int64_t, rank> stride = {
        {% for d in range(X.get_size() | length) %}{{kernel.stride(X, d)}}{% if not loop.last %}, {% endif %}{% endfor %}
    };
    const float* values = &{{kernel.index(X, [0] * (X.get_size() | length))}};
    constexpr int64_t last = rank - 1;
    int64_t spatial = 1;
    int64_t far = 0;
    bool spatial_contiguous = true;
    for (int64_t d = last; d >= 2; --d) {
        spatial_contiguous &= size[d] == 1 || stride[d] == spatial;
        spatial *= size[d];
        if (d != last) {
            far += (size[d] - 1) * stride[d];
        }
    }
    far += (size[0] - 1) * stride[0];

    for (int64_t c = 0; c < size[1]; ++c) {
        const float* src = values + c * stride[1];
        float a, spread;
        if constexpr (rank == 2) {
            const float first = src[0];
            const float mid = src[(size[0] / 2) * stride[0]];
            const float end = src[(size[0] - 1) * stride[0]];
            const float h0 = 0.5f * first + 0.5f * mid;
            const float h1 = 0.5f * mid + 0.5f * end;
            a = 0.5f * h0 + 0.5f * h1;
            spread = 0.5f * std::abs(first - mid)
                   + 0.5f * std::abs(mid - end) + std::abs(h0 - h1);
        } else {
            const auto end = (size[last] - 1) * stride[last];
            const float p00 = src[0], p01 = src[end];
            const float p10 = src[far], p11 = src[far + end];
            const float h0 = 0.5f * p00 + 0.5f * p01;
            const float h1 = 0.5f * p10 + 0.5f * p11;
            a = 0.5f * h0 + 0.5f * h1;
            spread = 0.5f * std::abs(p00 - p01)
                   + 0.5f * std::abs(p10 - p11) + std::abs(h0 - h1);
        }

        const float magnitude = std::abs(a);
        if (!(magnitude > 0.0f && magnitude <= 0x1p32f && magnitude >= 1.5f * spread)) {
            anchor[c] = 0.0f;
            continue;
        }

        const float lo = std::min(0.75f * a, 1.25f * a);
        const float hi = std::max(0.75f * a, 1.25f * a);
        bool valid = true;
        if (spatial_contiguous) {
            for (int64_t n = 0; n < size[0] && valid; ++n) {
                const float* row = src + n * stride[0];
                for (int64_t start = 0; start < spatial && valid; start += 64) {
                    const auto end = std::min(start + 64, spatial);
                    for (int64_t i = start; i < end; ++i) {
                        valid &= row[i] >= lo && row[i] <= hi;
                    }
                }
            }
        } else {
            std::array<int64_t, rank> index{};
            int64_t offset = 0;
            for (int64_t i = 0; i < size[0] * spatial; ++i) {
                const float v = src[offset];
                if (!(v >= lo && v <= hi)) {
                    valid = false;
                    break;
                }
                for (int64_t d = last; d >= 0; --d) {
                    if (d == 1) {
                        continue;
                    }
                    offset += stride[d];
                    if (++index[d] < size[d]) {
                        break;
                    }
                    offset -= index[d] * stride[d];
                    index[d] = 0;
                }
            }
        }
        anchor[c] = valid ? a : 0.0f;
    }
}
"""


class CppBatchNormAnchorTemplate(CppTemplate):
    def __init__(self, x: ir.Buffer, layout: ir.Layout) -> None:
        super().__init__("batch_norm_anchor", [x], layout, num_threads=1)

    def render(self, kernel, template_buffer_node=None, **kwargs):
        output = self.output_node if template_buffer_node is None else template_buffer_node
        return self._template_from_string(ANCHOR_TEMPLATE).render(
            template=self, kernel=kernel, X=self.input_nodes[0], A=output
        )
