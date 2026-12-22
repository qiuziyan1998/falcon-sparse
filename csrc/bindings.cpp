/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Adapted from Falcon-Infer e4ba7b3ac for a private dispatcher namespace.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <type_traits>
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "acl/acl.h"
#include "acl/acl_rt.h"
#include "kernels/resident_owner_rows.h"
#include <c10/core/Device.h>
#include <c10/util/Exception.h>
namespace falcon_sparse {
  extern void dsa_resident_sharded_union_impl(
    void* stream,
    void* topk_indices,
    void* split_boundary,
    void* row_req_indices,
    void* shard_packed,
    void* shard_mapping,
    void* shard_counts,
    void* request_state_indices,
    void* request_state_generations,
    void* state_tokens,
    void* state_slots,
    void* state_counts,
    void* state_generations,
    void* prior_slots,
    void* shard_miss_tokens,
    void* shard_miss_positions,
    void* shard_evictable_slots,
    uint32_t request_count,
    uint32_t state_row_count,
    uint32_t dummy_state_base,
    uint32_t rows_per_request,
    uint32_t row_width,
    uint32_t shard_count,
    uint32_t shard_capacity,
    uint32_t shard_count_stride,
    uint32_t shard_count_request_stride,
    uint32_t generation_stride,
    uint32_t core_count, uint32_t dcp_bits, uint32_t dcp_rank);

  extern void dsa_resident_sorted_plan_impl(
    void* stream,
    void* topk_indices,
    void* shard_packed,
    void* shard_mapping,
    void* shard_counts,
    void* request_block_table,
    void* request_state_indices,
    void* request_state_generations,
    void* state_tokens,
    void* state_slots,
    void* state_counts,
    void* state_generations,
    void* prior_slots,
    void* shard_miss_tokens,
    void* shard_miss_positions,
    void* shard_evictable_slots,
    void* miss_tokens,
    void* miss_counts,
    void* target_slots,
    uint32_t request_count,
    uint32_t state_row_count,
    uint32_t dummy_state_base,
    uint32_t rows_per_request,
    uint32_t row_width,
    uint32_t shard_count,
    uint32_t capacity,
    uint32_t shard_count_stride,
    uint32_t shard_count_request_stride,
    uint32_t miss_count_stride,
    uint32_t generation_stride,
    uint32_t block_table_width,
    uint32_t block_size,
    uint32_t core_count, uint32_t dcp_bits, uint32_t dcp_rank,
    void* live_origins, void* selected_counts);
namespace resident_membership {
extern decltype(::falcon_sparse::dsa_resident_sharded_union_impl) dsa_resident_sharded_union_impl;
extern decltype(::falcon_sparse::dsa_resident_sorted_plan_impl) dsa_resident_sorted_plan_impl;
}
namespace resident_dcp {
extern decltype(::falcon_sparse::dsa_resident_sharded_union_impl) dsa_resident_sharded_union_impl;
extern decltype(::falcon_sparse::dsa_resident_sorted_plan_impl) dsa_resident_sorted_plan_impl;
}

// Extend only the owner launchers. Replicated callers keep the original ABI.
template <class... Tail, class... Args>
auto resident_owner_signature(void (*)(Args...)) -> void (&)(Args..., Tail...);
using OwnerUnion = std::remove_reference_t<decltype(resident_owner_signature<const ResidentOwnerRows&>(
    &dsa_resident_sharded_union_impl))>;
using OwnerPlan = std::remove_reference_t<decltype(resident_owner_signature<void*, uint32_t>(&dsa_resident_sorted_plan_impl))>;
namespace resident_dcp_free {
extern decltype(::falcon_sparse::dsa_resident_sorted_plan_impl) dsa_resident_sorted_plan_impl;
}
namespace resident_dcp_owner_free {
extern OwnerPlan dsa_resident_sorted_plan_impl;
}
namespace resident_dcp_owner {
extern OwnerUnion dsa_resident_sharded_union_impl;
extern OwnerPlan dsa_resident_sorted_plan_impl;
}
namespace {

uint32_t resident_vector_core_count(const at::Tensor &tensor)
{
    static thread_local int32_t cached_device = -1;
    static thread_local int64_t cached_aiv_count = 0;
    const int32_t current_device =
        static_cast<int32_t>(tensor.get_device());
    if (current_device != cached_device || cached_aiv_count <= 0) {
        TORCH_CHECK(
            aclGetDeviceCapability(
                current_device,
                ACL_DEVICE_INFO_VECTOR_CORE_NUM,
                &cached_aiv_count) == ACL_SUCCESS,
            "failed to query the NPU vector core count");
        cached_device = current_device;
    }
    TORCH_CHECK(cached_aiv_count > 0,
                "NPU reported no available vector cores");
    return static_cast<uint32_t>(cached_aiv_count);
}

uint32_t resident_dcp_bits(int64_t size, int64_t rank)
{
    TORCH_CHECK((size == 2 || size == 4 || size == 8) && rank >= 0 && rank < size,
                "resident DCP requires a valid rank in a 2, 4 or 8-way group");
    return size == 2 ? 1 : size == 4 ? 2 : 3;
}

using OwnerTensor = const c10::optional<at::Tensor>&;

void check_gathered_topk(const at::Tensor& output, const at::Tensor& gathered) {
    TORCH_CHECK(gathered.device() == output.device() && gathered.scalar_type() == at::kInt &&
                gathered.dim() == 3 && gathered.size(0) > 0 && gathered.size(0) <= INT32_MAX &&
                gathered.size(1) == 1 && gathered.size(2) == output.size(-1) && gathered.is_contiguous() &&
                !output.is_alias_of(gathered), "owner Top-K needs a separate contiguous int32 gather packet");
}

ResidentOwnerRows resident_owner_rows(const at::Tensor& output, const at::Tensor& gathered,
    const at::Tensor& inverse, OwnerTensor lanes, OwnerTensor positions, OwnerTensor published,
    int64_t actual, bool reject) {
    check_gathered_topk(output, gathered);
    const auto rows = output.size(0);
    const auto device = output.device();
    TORCH_CHECK(rows <= INT32_MAX && actual >= 0 && actual <= rows && inverse.device() == device &&
                inverse.scalar_type() == at::kLong && inverse.dim() == 1 && inverse.is_contiguous() &&
                inverse.numel() <= INT32_MAX, "invalid DCP owner inverse row map or active extent");
    TORCH_CHECK(!lanes || (lanes->device() == device && lanes->scalar_type() == at::kLong && lanes->dim() == 1 &&
                lanes->numel() == rows && lanes->is_contiguous()), "invalid DCP bounded planner lanes");
    TORCH_CHECK((!reject || positions) && (!positions || (positions->device() == device &&
                (positions->scalar_type() == at::kInt || positions->scalar_type() == at::kLong) &&
                positions->dim() == 1 && positions->numel() >= (reject ? rows : actual) &&
                positions->is_contiguous())), "invalid DCP owner causal positions");
    TORCH_CHECK(!published || (published->device() == device && published->scalar_type() == at::kInt &&
                (published->dim() == 2 || (published->dim() == 3 && published->size(1) == 1)) &&
                published->size(0) >= rows && published->size(-1) >= output.size(-1) &&
                published->stride(-1) == 1 && published->stride(0) >= output.size(-1) &&
                published->stride(0) <= INT32_MAX && published->stride(0) % 8 == 0 &&
                reinterpret_cast<std::uintptr_t>(published->data_ptr()) % 32 == 0 &&
                !published->is_alias_of(output) && !published->is_alias_of(gathered)),
                "invalid raw DCP owner publication buffer");
    return {gathered.data_ptr(), inverse.data_ptr(), lanes ? lanes->data_ptr() : nullptr,
            positions ? positions->data_ptr() : nullptr, published ? published->data_ptr() : nullptr,
            static_cast<uint32_t>(gathered.size(0)), static_cast<uint32_t>(inverse.numel()),
            static_cast<uint32_t>(rows), static_cast<uint32_t>(actual),
            positions ? static_cast<uint32_t>(positions->element_size()) : 0U,
            published ? static_cast<uint32_t>(published->stride(0)) : 0U, static_cast<uint32_t>(reject)};
}

template <bool QueryMembership, bool Dcp = false, typename... OwnerArgs>
at::Tensor resident_sharded_union_common_(
    const at::Tensor &topk_indices,
    const at::Tensor &split_boundary,
    const at::Tensor &row_req_indices,
    at::Tensor &shard_packed,
    at::Tensor &shard_mapping,
    at::Tensor &shard_counts,
    const at::Tensor &request_state_indices,
    const at::Tensor &request_state_generations,
    at::Tensor &state_tokens,
    at::Tensor &state_slots,
    at::Tensor &state_counts,
    const at::Tensor &state_generations,
    at::Tensor &prior_slots,
    at::Tensor &shard_miss_tokens,
    at::Tensor &shard_miss_positions,
    at::Tensor &shard_evictable_slots,
    int64_t mtp,
    int64_t dummy_state_base, int64_t dcp_size = 1, int64_t dcp_rank = 0, OwnerArgs... owner_args)
{
    const auto dcp_bits = Dcp ? resident_dcp_bits(dcp_size, dcp_rank) : 0;
    const auto device = topk_indices.device();
    TORCH_CHECK(
        topk_indices.is_privateuseone() &&
            split_boundary.device() == device &&
            row_req_indices.device() == device &&
            shard_packed.device() == device &&
            shard_mapping.device() == device &&
            shard_counts.device() == device &&
            request_state_indices.device() == device &&
            request_state_generations.device() == device &&
            state_tokens.device() == device &&
            state_slots.device() == device &&
            state_counts.device() == device &&
            state_generations.device() == device &&
            prior_slots.device() == device &&
            shard_miss_tokens.device() == device &&
            shard_miss_positions.device() == device &&
            shard_evictable_slots.device() == device,
        "resident sharded-sort tensors must share one NPU device");
    TORCH_CHECK(
        topk_indices.scalar_type() == at::kInt &&
            split_boundary.scalar_type() == at::kInt &&
            row_req_indices.scalar_type() == at::kInt &&
            shard_packed.scalar_type() == at::kInt &&
            shard_mapping.scalar_type() == at::kShort &&
            shard_counts.scalar_type() == at::kInt &&
            request_state_indices.scalar_type() == at::kInt &&
            request_state_generations.scalar_type() == at::kLong &&
            state_tokens.scalar_type() == at::kInt &&
            state_slots.scalar_type() == at::kShort &&
            state_counts.scalar_type() == at::kInt &&
            state_generations.scalar_type() == at::kLong &&
            prior_slots.scalar_type() == at::kShort &&
            shard_miss_tokens.scalar_type() == at::kInt &&
            shard_miss_positions.scalar_type() == at::kShort &&
            shard_evictable_slots.scalar_type() == at::kShort,
        "resident sharded-union tensor dtypes are invalid");
    TORCH_CHECK(
        topk_indices.is_contiguous() &&
            split_boundary.is_contiguous() &&
            row_req_indices.is_contiguous() &&
            shard_packed.is_contiguous() &&
            shard_mapping.is_contiguous() &&
            shard_counts.is_contiguous() &&
            request_state_indices.is_contiguous() &&
            request_state_generations.is_contiguous() &&
            state_tokens.is_contiguous() &&
            state_slots.is_contiguous() &&
            state_counts.is_contiguous() &&
            state_generations.is_contiguous() &&
            prior_slots.is_contiguous() &&
            shard_miss_tokens.is_contiguous() &&
            shard_miss_positions.is_contiguous() &&
            shard_evictable_slots.is_contiguous(),
        "resident sharded-sort tensors must be contiguous");
    TORCH_CHECK(
        (topk_indices.dim() == 2 ||
            (topk_indices.dim() == 3 &&
             topk_indices.size(1) == 1)) &&
            split_boundary.dim() == 1 &&
            row_req_indices.dim() == 1 &&
            shard_packed.dim() == 3 &&
            shard_mapping.dim() == 3 &&
            shard_counts.dim() == 3 &&
            request_state_indices.dim() == 1 &&
            request_state_generations.dim() == 1 &&
            state_tokens.dim() == 3 &&
            state_slots.dim() == 3 &&
            state_counts.dim() == 3 &&
            state_generations.dim() == 2 &&
            prior_slots.dim() == 3 &&
            shard_miss_tokens.dim() == 3 &&
            shard_miss_positions.dim() == 3 &&
            shard_evictable_slots.dim() == 3,
        "resident sharded-sort tensor ranks are invalid");

    const int64_t row_count = topk_indices.size(0);
    const int64_t request_count = shard_packed.size(0);
    TORCH_CHECK(
        request_count > 0 && row_count > 0 &&
            row_count % request_count == 0,
        "resident sharded-sort rows must be request-major");
    const int64_t rows_per_request = row_count / request_count;
    const int64_t row_width = topk_indices.numel() / row_count;
    const int64_t request_width = rows_per_request * row_width;
    const int64_t shard_count = shard_packed.size(1);
    const int64_t shard_capacity = shard_packed.size(2);
    const int64_t shard_count_stride = shard_counts.size(2);
    const int64_t shard_count_request_stride =
        shard_counts.size(1) * shard_count_stride;
    const int64_t state_row_count = state_tokens.size(0);
    const int64_t generation_stride = state_generations.size(1);
    TORCH_CHECK(
        mtp >= 1 && mtp <= 2 && rows_per_request == mtp,
        "resident sharded union currently requires MTP=1 or MTP=2");
    TORCH_CHECK(
        row_width == 2048 &&
            shard_count >= 1 && shard_count <= 8 &&
            (shard_count & (shard_count - 1)) == 0 &&
            shard_capacity == request_width &&
            request_width % (16 * shard_count) == 0 &&
            split_boundary.numel() >= row_count &&
            row_req_indices.numel() >= row_count &&
            shard_mapping.size(0) == request_count &&
            shard_mapping.size(1) == shard_count &&
            shard_mapping.size(2) == request_width &&
            shard_counts.size(0) == request_count &&
            shard_counts.size(1) == shard_count &&
            shard_count_stride >= 16 && shard_count_stride % 16 == 0 &&
            dummy_state_base >= request_count &&
            state_row_count >= dummy_state_base + request_count &&
            state_slots.sizes() == state_tokens.sizes() &&
            state_tokens.size(1) == shard_count &&
            state_tokens.size(2) == shard_capacity &&
            state_counts.size(0) == state_row_count &&
            state_counts.size(1) == shard_count &&
            state_counts.size(2) == shard_count_stride &&
            state_generations.size(0) == state_row_count &&
            generation_stride >= 8 && generation_stride % 8 == 0 &&
            prior_slots.sizes() == shard_packed.sizes() &&
            shard_miss_tokens.sizes() == shard_packed.sizes() &&
            shard_miss_positions.sizes() == shard_packed.sizes() &&
            shard_evictable_slots.sizes() == shard_packed.sizes() &&
            request_state_indices.numel() >= request_count &&
            request_state_generations.numel() >= request_count,
        "resident sharded-sort workspace shapes are invalid");
    TORCH_CHECK(
        reinterpret_cast<std::uintptr_t>(
            shard_packed.data_ptr()) % 64 == 0 &&
            reinterpret_cast<std::uintptr_t>(
                shard_mapping.data_ptr()) % 64 == 0 &&
            reinterpret_cast<std::uintptr_t>(
                shard_counts.data_ptr()) % 64 == 0 &&
            reinterpret_cast<std::uintptr_t>(
                state_tokens.data_ptr()) % 64 == 0 &&
            reinterpret_cast<std::uintptr_t>(
                state_slots.data_ptr()) % 64 == 0 &&
            reinterpret_cast<std::uintptr_t>(
                state_counts.data_ptr()) % 64 == 0 &&
            reinterpret_cast<std::uintptr_t>(
                state_generations.data_ptr()) % 64 == 0 &&
            reinterpret_cast<std::uintptr_t>(
                prior_slots.data_ptr()) % 64 == 0 &&
            reinterpret_cast<std::uintptr_t>(
                shard_miss_tokens.data_ptr()) % 64 == 0 &&
            reinterpret_cast<std::uintptr_t>(
                shard_miss_positions.data_ptr()) % 64 == 0 &&
            reinterpret_cast<std::uintptr_t>(
                shard_evictable_slots.data_ptr()) % 64 == 0,
        "resident sharded-sort output bases must be 64-byte aligned");

    const c10_npu::OptionalNPUGuard npu_guard(device);
    const uint32_t core_count =
        resident_vector_core_count(topk_indices);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    void* topk_ptr = topk_indices.data_ptr();
    void* boundary_ptr = split_boundary.data_ptr();
    void* row_request_ptr = row_req_indices.data_ptr();
    void* packed_ptr = shard_packed.data_ptr();
    void* mapping_ptr = shard_mapping.data_ptr();
    void* count_ptr = shard_counts.data_ptr();
    void* request_state_ptr = request_state_indices.data_ptr();
    void* request_generation_ptr =
        request_state_generations.data_ptr();
    void* state_token_ptr = state_tokens.data_ptr();
    void* state_slot_ptr = state_slots.data_ptr();
    void* state_count_ptr = state_counts.data_ptr();
    void* state_generation_ptr = state_generations.data_ptr();
    void* prior_slot_ptr = prior_slots.data_ptr();
    void* shard_miss_token_ptr = shard_miss_tokens.data_ptr();
    void* shard_miss_position_ptr = shard_miss_positions.data_ptr();
    void* shard_evictable_slot_ptr = shard_evictable_slots.data_ptr();
    at_npu::native::OpCommand cmd;
    cmd.Name(sizeof...(OwnerArgs) ? "npu_dsa_resident_dcp_owner_union_" : Dcp ? "npu_dsa_resident_dcp_union_" :
        (QueryMembership ? "npu_dsa_resident_membership_union_" : "npu_dsa_resident_sharded_union_"));
    auto launch = [&]() {
        if constexpr (sizeof...(OwnerArgs) != 0) {
            auto owner = resident_owner_rows(topk_indices, owner_args...);
            return [owner](auto... args) { resident_dcp_owner::dsa_resident_sharded_union_impl(args..., owner); };
        } else {
            return Dcp ? &resident_dcp::dsa_resident_sharded_union_impl :
                &resident_membership::dsa_resident_sharded_union_impl;
        }
    }();
    cmd.SetCustomHandler([launch,
        stream, topk_ptr, boundary_ptr, row_request_ptr,
        packed_ptr, mapping_ptr, count_ptr, request_state_ptr,
        request_generation_ptr, state_token_ptr, state_slot_ptr,
        state_count_ptr, state_generation_ptr, prior_slot_ptr,
        shard_miss_token_ptr, shard_miss_position_ptr,
        shard_evictable_slot_ptr,
        request_count, state_row_count, dummy_state_base,
        rows_per_request, row_width, shard_count, shard_capacity,
        shard_count_stride, shard_count_request_stride,
        generation_stride, core_count, dcp_bits, dcp_rank]() -> int {
        launch(
            stream, topk_ptr, boundary_ptr, row_request_ptr,
            packed_ptr, mapping_ptr, count_ptr, request_state_ptr,
            request_generation_ptr, state_token_ptr, state_slot_ptr,
            state_count_ptr, state_generation_ptr, prior_slot_ptr,
            shard_miss_token_ptr, shard_miss_position_ptr,
            shard_evictable_slot_ptr,
            static_cast<uint32_t>(request_count),
            static_cast<uint32_t>(state_row_count),
            static_cast<uint32_t>(dummy_state_base),
            static_cast<uint32_t>(rows_per_request),
            static_cast<uint32_t>(row_width),
            static_cast<uint32_t>(shard_count),
            static_cast<uint32_t>(shard_capacity),
            static_cast<uint32_t>(shard_count_stride),
            static_cast<uint32_t>(shard_count_request_stride),
            static_cast<uint32_t>(generation_stride),
            core_count, dcp_bits, static_cast<uint32_t>(dcp_rank));
        return 0;
    });
    cmd.Run();
    return shard_counts;
}

}  // namespace

template <bool QueryMembership>
at::Tensor npu_dsa_resident_sharded_union_(
    const at::Tensor &topk_indices,
    const at::Tensor &split_boundary,
    const at::Tensor &row_req_indices,
    at::Tensor &shard_packed,
    at::Tensor &shard_mapping,
    at::Tensor &shard_counts,
    const at::Tensor &request_state_indices,
    const at::Tensor &request_state_generations,
    at::Tensor &state_tokens,
    at::Tensor &state_slots,
    at::Tensor &state_counts,
    const at::Tensor &state_generations,
    at::Tensor &prior_slots,
    at::Tensor &shard_miss_tokens,
    at::Tensor &shard_miss_positions,
    at::Tensor &shard_evictable_slots,
    int64_t mtp,
    int64_t dummy_state_base)
{
    return resident_sharded_union_common_<QueryMembership>(
        topk_indices, split_boundary, row_req_indices,
        shard_packed, shard_mapping, shard_counts,
        request_state_indices, request_state_generations,
        state_tokens, state_slots, state_counts, state_generations,
        prior_slots, shard_miss_tokens, shard_miss_positions,
        shard_evictable_slots, mtp, dummy_state_base);
}

template <bool QueryMembership = false, bool Dcp = false, bool FreeFirst = false, typename... OwnerArgs>
static at::Tensor resident_sorted_plan_common_(
    at::Tensor &topk_indices,
    const at::Tensor &shard_packed,
    const at::Tensor &shard_mapping,
    at::Tensor &shard_counts,
    const at::Tensor &request_block_table,
    const at::Tensor &request_state_indices,
    const at::Tensor &request_state_generations,
    at::Tensor &state_tokens,
    at::Tensor &state_slots,
    at::Tensor &state_counts,
    at::Tensor &state_generations,
    at::Tensor &prior_slots,
    const at::Tensor &shard_miss_tokens,
    const at::Tensor &shard_miss_positions,
    const at::Tensor &shard_evictable_slots,
    at::Tensor &miss_tokens,
    at::Tensor &miss_counts,
    at::Tensor &target_slots,
    int64_t block_size,
    int64_t dummy_state_base,
    bool fused_remap,
    const at::Tensor &live_origins = {},
    at::Tensor selected_counts = {},
    int64_t dcp_size = 1, int64_t dcp_rank = 0, OwnerArgs... owner_args)
{
    const auto device = topk_indices.device();
    const auto dcp_bits = Dcp ? resident_dcp_bits(dcp_size, dcp_rank) : 0;
    void* origin_ptr = nullptr;
    void* selected_count_ptr = nullptr;
    TORCH_CHECK(
        topk_indices.is_privateuseone() &&
            shard_packed.device() == device &&
            shard_mapping.device() == device &&
            shard_counts.device() == device &&
            request_block_table.device() == device &&
            request_state_indices.device() == device &&
            request_state_generations.device() == device &&
            state_tokens.device() == device &&
            state_slots.device() == device &&
            state_counts.device() == device &&
            state_generations.device() == device &&
            prior_slots.device() == device &&
            shard_miss_tokens.device() == device &&
            shard_miss_positions.device() == device &&
            shard_evictable_slots.device() == device &&
            miss_tokens.device() == device &&
            miss_counts.device() == device &&
            target_slots.device() == device,
        "sorted-resident tensors must share one NPU device");
    TORCH_CHECK(
        topk_indices.scalar_type() == at::kInt &&
            shard_packed.scalar_type() == at::kInt &&
            shard_mapping.scalar_type() == at::kShort &&
            shard_counts.scalar_type() == at::kInt &&
            request_block_table.scalar_type() == at::kInt &&
            request_state_indices.scalar_type() == at::kInt &&
            request_state_generations.scalar_type() == at::kLong &&
            state_tokens.scalar_type() == at::kInt &&
            state_slots.scalar_type() == at::kShort &&
            state_counts.scalar_type() == at::kInt &&
            state_generations.scalar_type() == at::kLong &&
            prior_slots.scalar_type() == at::kShort &&
            shard_miss_tokens.scalar_type() == at::kInt &&
            shard_miss_positions.scalar_type() == at::kShort &&
            shard_evictable_slots.scalar_type() == at::kShort &&
            miss_tokens.scalar_type() == at::kInt &&
            miss_counts.scalar_type() == at::kInt &&
            target_slots.scalar_type() == at::kLong,
        "sorted-resident tensor dtypes are invalid");
    TORCH_CHECK(
        topk_indices.is_contiguous() &&
            shard_packed.is_contiguous() &&
            shard_mapping.is_contiguous() &&
            shard_counts.is_contiguous() &&
            request_block_table.is_contiguous() &&
            request_state_indices.is_contiguous() &&
            request_state_generations.is_contiguous() &&
            state_tokens.is_contiguous() &&
            state_slots.is_contiguous() &&
            state_counts.is_contiguous() &&
            state_generations.is_contiguous() &&
            prior_slots.is_contiguous() &&
            shard_miss_tokens.is_contiguous() &&
            shard_miss_positions.is_contiguous() &&
            shard_evictable_slots.is_contiguous() &&
            miss_tokens.is_contiguous() &&
            miss_counts.is_contiguous() &&
            target_slots.is_contiguous(),
        "sorted-resident tensors must be contiguous");
    TORCH_CHECK(
        (topk_indices.dim() == 2 ||
            (topk_indices.dim() == 3 &&
             topk_indices.size(1) == 1)) &&
            shard_packed.dim() == 3 &&
            shard_mapping.dim() == 3 &&
            shard_counts.dim() == 3 &&
            request_block_table.dim() == 2 &&
            request_state_indices.dim() == 1 &&
            request_state_generations.dim() == 1 &&
            state_tokens.dim() == 3 &&
            state_slots.dim() == 3 &&
            state_counts.dim() == 3 &&
            state_generations.dim() == 2 &&
            prior_slots.dim() == 3 &&
            shard_miss_tokens.dim() == 3 &&
            shard_miss_positions.dim() == 3 &&
            shard_evictable_slots.dim() == 3 &&
            miss_tokens.dim() == 2 &&
            miss_counts.dim() == 2 &&
            target_slots.dim() == 2,
        "sorted-resident tensor ranks are invalid");

    const int64_t request_count = shard_packed.size(0);
    const int64_t shard_count = shard_packed.size(1);
    const int64_t capacity = shard_packed.size(2);
    const int64_t row_count = topk_indices.size(0);
    TORCH_CHECK(
        request_count > 0 && row_count > 0 &&
            row_count % request_count == 0,
        "sorted-resident top-k rows must be request-major");
    const int64_t rows_per_request = row_count / request_count;
    const int64_t row_width = topk_indices.numel() / row_count;
    const int64_t request_width = rows_per_request * row_width;
    const int64_t state_row_count = state_tokens.size(0);
    const int64_t shard_count_stride = shard_counts.size(2);
    const int64_t shard_count_request_stride =
        shard_counts.size(1) * shard_count_stride;
    const int64_t miss_count_stride = miss_counts.size(1);
    const int64_t generation_stride = state_generations.size(1);
    const int64_t block_table_width = request_block_table.size(1);
    TORCH_CHECK(
        rows_per_request >= 1 && rows_per_request <= 2 &&
            row_width == 2048 &&
            capacity == request_width &&
            shard_count >= 1 && shard_count <= 8 &&
            (shard_count & (shard_count - 1)) == 0 &&
            request_width % (16 * shard_count) == 0 &&
            block_size > 0 &&
            block_table_width * block_size >= capacity,
        "sorted-resident dimensions are unsupported");
    TORCH_CHECK(
        dummy_state_base >= request_count &&
            state_row_count >= dummy_state_base + request_count &&
            state_slots.sizes() == state_tokens.sizes() &&
            state_tokens.size(1) == shard_count &&
            state_tokens.size(2) == capacity &&
            state_counts.size(0) == state_row_count &&
            state_counts.size(1) == shard_count &&
            state_counts.size(2) == shard_count_stride &&
            state_generations.size(0) == state_row_count &&
            generation_stride >= 8 && generation_stride % 8 == 0,
        "sorted-resident persistent-state shapes are invalid");
    TORCH_CHECK(
        shard_mapping.size(0) == request_count &&
            shard_mapping.size(1) == shard_count &&
            shard_mapping.size(2) == request_width &&
            shard_counts.size(0) == request_count &&
            shard_counts.size(1) == shard_count &&
            shard_count_stride >= 16 && shard_count_stride % 16 == 0 &&
            prior_slots.sizes() == shard_packed.sizes() &&
            shard_miss_tokens.sizes() == shard_packed.sizes() &&
            shard_miss_positions.sizes() == shard_packed.sizes() &&
            shard_evictable_slots.sizes() == shard_packed.sizes() &&
            miss_tokens.size(0) == request_count &&
            miss_tokens.size(1) == capacity &&
            miss_counts.size(0) == request_count &&
            miss_count_stride >= 16 && miss_count_stride % 16 == 0 &&
            target_slots.sizes() == miss_tokens.sizes() &&
            request_block_table.size(0) >= request_count &&
            request_state_indices.numel() >= request_count &&
            request_state_generations.numel() >= request_count,
        "sorted-resident workspace shapes are invalid");
    TORCH_CHECK(
        reinterpret_cast<std::uintptr_t>(
            shard_counts.data_ptr()) % 64 == 0 &&
            reinterpret_cast<std::uintptr_t>(
                state_tokens.data_ptr()) % 64 == 0 &&
            reinterpret_cast<std::uintptr_t>(
                state_slots.data_ptr()) % 64 == 0 &&
            reinterpret_cast<std::uintptr_t>(
                state_counts.data_ptr()) % 64 == 0 &&
            reinterpret_cast<std::uintptr_t>(
                state_generations.data_ptr()) % 64 == 0 &&
            reinterpret_cast<std::uintptr_t>(
                prior_slots.data_ptr()) % 64 == 0 &&
            reinterpret_cast<std::uintptr_t>(
                shard_miss_tokens.data_ptr()) % 64 == 0 &&
            reinterpret_cast<std::uintptr_t>(
                shard_miss_positions.data_ptr()) % 64 == 0 &&
            reinterpret_cast<std::uintptr_t>(
                shard_evictable_slots.data_ptr()) % 64 == 0 &&
            reinterpret_cast<std::uintptr_t>(
                miss_counts.data_ptr()) % 64 == 0,
        "sorted-resident cacheline-owned buffers must be 64-byte aligned");

    if constexpr (Dcp) {
        TORCH_CHECK(fused_remap && block_size == 128 &&
                    live_origins.device() == device && live_origins.scalar_type() == at::kInt &&
                    live_origins.dim() == 1 && live_origins.numel() == request_count &&
                    live_origins.is_contiguous() && selected_counts.device() == device &&
                    selected_counts.scalar_type() == at::kInt && selected_counts.dim() == 2 &&
                    selected_counts.size(0) == topk_indices.size(0) &&
                    selected_counts.size(1) == 16 && selected_counts.is_contiguous() &&
                    reinterpret_cast<std::uintptr_t>(selected_counts.data_ptr()) % 64 == 0,
                    "invalid resident DCP origins or selected-count workspace");
        origin_ptr = live_origins.data_ptr();
        selected_count_ptr = selected_counts.data_ptr();
    }
    const c10_npu::OptionalNPUGuard npu_guard(device);
    const uint32_t core_count =
        resident_vector_core_count(topk_indices);
    aclrtStream stream = c10_npu::getCurrentNPUStream().stream();
    void* topk_ptr = topk_indices.data_ptr();
    void* packed_ptr = shard_packed.data_ptr();
    void* mapping_ptr = shard_mapping.data_ptr();
    void* shard_count_ptr = shard_counts.data_ptr();
    void* block_table_ptr = request_block_table.data_ptr();
    void* request_state_ptr = request_state_indices.data_ptr();
    void* request_generation_ptr =
        request_state_generations.data_ptr();
    void* state_token_ptr = state_tokens.data_ptr();
    void* state_slot_ptr = state_slots.data_ptr();
    void* state_count_ptr = state_counts.data_ptr();
    void* state_generation_ptr = state_generations.data_ptr();
    void* prior_slot_ptr = prior_slots.data_ptr();
    void* shard_miss_token_ptr = shard_miss_tokens.data_ptr();
    void* shard_miss_position_ptr = shard_miss_positions.data_ptr();
    void* shard_evictable_slot_ptr = shard_evictable_slots.data_ptr();
    void* miss_token_ptr = miss_tokens.data_ptr();
    void* miss_count_ptr = miss_counts.data_ptr();
    void* target_ptr = target_slots.data_ptr();
    at_npu::native::OpCommand cmd;
    cmd.Name(sizeof...(OwnerArgs) ? "npu_dsa_resident_dcp_owner_plan_" : Dcp ? "npu_dsa_resident_dcp_plan_" : (QueryMembership
        ? "npu_dsa_resident_membership_plan_"
        : (fused_remap
            ? "npu_dsa_resident_sorted_plan_"
            : "npu_dsa_resident_sorted_plan_no_remap_")));
    auto impl = [&]() {
        if constexpr (sizeof...(OwnerArgs) != 0) {
            const at::Tensor& gathered = std::get<0>(std::tie(owner_args...));
            check_gathered_topk(topk_indices, gathered);
            auto plan = FreeFirst ? &resident_dcp_owner_free::dsa_resident_sorted_plan_impl
                                  : &resident_dcp_owner::dsa_resident_sorted_plan_impl;
            return [plan, packet = gathered.data_ptr(), rows = static_cast<uint32_t>(gathered.size(0))](auto... args) {
                plan(args..., packet, rows);
            };
        } else if constexpr (Dcp) {
            return FreeFirst ? &resident_dcp_free::dsa_resident_sorted_plan_impl
                             : &resident_dcp::dsa_resident_sorted_plan_impl;
        } else {
            return &resident_membership::dsa_resident_sorted_plan_impl;
        }
    }();
    cmd.SetCustomHandler([impl,
        stream, topk_ptr, packed_ptr, mapping_ptr,
        shard_count_ptr, block_table_ptr, request_state_ptr,
        request_generation_ptr, state_token_ptr, state_slot_ptr,
        state_count_ptr, state_generation_ptr,
        prior_slot_ptr, shard_miss_token_ptr,
        shard_miss_position_ptr, shard_evictable_slot_ptr,
        miss_token_ptr, miss_count_ptr, target_ptr,
        request_count, state_row_count, dummy_state_base,
        rows_per_request, row_width, shard_count, capacity,
        shard_count_stride, shard_count_request_stride,
        miss_count_stride, generation_stride,
        block_table_width, block_size,
        core_count, dcp_bits, dcp_rank, origin_ptr, selected_count_ptr]() -> int {
        impl(
            stream, topk_ptr, packed_ptr, mapping_ptr,
            shard_count_ptr, block_table_ptr, request_state_ptr,
            request_generation_ptr, state_token_ptr, state_slot_ptr,
            state_count_ptr, state_generation_ptr,
            prior_slot_ptr, shard_miss_token_ptr,
            shard_miss_position_ptr, shard_evictable_slot_ptr,
            miss_token_ptr, miss_count_ptr,
            target_ptr,
            static_cast<uint32_t>(request_count),
            static_cast<uint32_t>(state_row_count),
            static_cast<uint32_t>(dummy_state_base),
            static_cast<uint32_t>(rows_per_request),
            static_cast<uint32_t>(row_width),
            static_cast<uint32_t>(shard_count),
            static_cast<uint32_t>(capacity),
            static_cast<uint32_t>(shard_count_stride),
            static_cast<uint32_t>(shard_count_request_stride),
            static_cast<uint32_t>(miss_count_stride),
            static_cast<uint32_t>(generation_stride),
            static_cast<uint32_t>(block_table_width),
            static_cast<uint32_t>(block_size),
            core_count, dcp_bits, static_cast<uint32_t>(dcp_rank), origin_ptr, selected_count_ptr);
        return 0;
    });
    cmd.Run();
    return miss_counts;
}

template <bool QueryMembership>
at::Tensor npu_dsa_resident_sorted_plan_(
    at::Tensor &topk_indices,
    const at::Tensor &shard_packed,
    const at::Tensor &shard_mapping,
    at::Tensor &shard_counts,
    const at::Tensor &request_block_table,
    const at::Tensor &request_state_indices,
    const at::Tensor &request_state_generations,
    at::Tensor &state_tokens,
    at::Tensor &state_slots,
    at::Tensor &state_counts,
    at::Tensor &state_generations,
    at::Tensor &prior_slots,
    const at::Tensor &shard_miss_tokens,
    const at::Tensor &shard_miss_positions,
    const at::Tensor &shard_evictable_slots,
    at::Tensor &miss_tokens,
    at::Tensor &miss_counts,
    at::Tensor &target_slots,
    int64_t block_size,
    int64_t dummy_state_base)
{
    return resident_sorted_plan_common_<QueryMembership>(
        topk_indices, shard_packed, shard_mapping, shard_counts,
        request_block_table, request_state_indices,
        request_state_generations, state_tokens, state_slots,
        state_counts, state_generations, prior_slots,
        shard_miss_tokens, shard_miss_positions, shard_evictable_slots,
        miss_tokens, miss_counts, target_slots,
        block_size, dummy_state_base, true);
}
}  // namespace falcon_sparse

TORCH_LIBRARY(falcon_sparse, ops) {
    const std::string resident_union_args =
        "Tensor split_boundary, Tensor row_req_indices, "
        "Tensor(a!) shard_packed, Tensor(b!) shard_mapping, "
        "Tensor(c!) shard_counts, Tensor request_state_indices, "
        "Tensor request_state_generations, Tensor state_tokens, "
        "Tensor state_slots, Tensor(d!) state_counts, "
        "Tensor state_generations, Tensor(e!) prior_slots, "
        "Tensor(f!) shard_miss_tokens, "
        "Tensor(g!) shard_miss_positions, "
        "Tensor(h!) shard_evictable_slots, "
        "int mtp, int dummy_state_base";
    ops.def(("npu_dsa_resident_membership_union_(Tensor(i!) topk_indices, " +
             resident_union_args + ") -> Tensor(c!)").c_str());
    ops.impl(
        "npu_dsa_resident_membership_union_",
        torch::kPrivateUse1,
        &falcon_sparse::npu_dsa_resident_sharded_union_<true>);
    ops.def(("npu_dsa_resident_dcp_union_(Tensor(i!) topk_indices, " +
             resident_union_args + ", int dcp_size, int dcp_rank) -> Tensor(c!)").c_str());
    ops.impl("npu_dsa_resident_dcp_union_", torch::kPrivateUse1,
        &falcon_sparse::resident_sharded_union_common_<true, true>);
    ops.def(("npu_dsa_resident_dcp_owner_union_(Tensor(i!) topk_indices, " + resident_union_args +
             ", int dcp_size, int dcp_rank, Tensor gathered, Tensor inverse, Tensor? lanes, Tensor? positions,"
             " Tensor(j!)? published, int actual_rows, bool reject) -> Tensor(c!)").c_str());
    ops.impl("npu_dsa_resident_dcp_owner_union_", torch::kPrivateUse1,
        &falcon_sparse::resident_sharded_union_common_<true, true, const at::Tensor&, const at::Tensor&,
            falcon_sparse::OwnerTensor, falcon_sparse::OwnerTensor, falcon_sparse::OwnerTensor, int64_t, bool>);
    const std::string resident_plan_args =
        "(Tensor(a!) topk_indices, "
        "Tensor shard_packed, Tensor shard_mapping, "
        "Tensor(j!) shard_counts, Tensor request_block_table, "
        "Tensor request_state_indices, "
        "Tensor request_state_generations, "
        "Tensor(b!) state_tokens, Tensor(c!) state_slots, "
        "Tensor(d!) state_counts, Tensor(e!) state_generations, "
        "Tensor(f!) prior_slots, Tensor shard_miss_tokens, "
        "Tensor shard_miss_positions, Tensor shard_evictable_slots, "
        "Tensor(g!) miss_tokens, Tensor(h!) miss_counts, "
        "Tensor(i!) target_slots, int block_size, "
        "int dummy_state_base";
    ops.def(("npu_dsa_resident_membership_plan_" + resident_plan_args + ") -> Tensor(h!)").c_str());
    ops.impl(
        "npu_dsa_resident_membership_plan_",
        torch::kPrivateUse1,
        &falcon_sparse::npu_dsa_resident_sorted_plan_<true>);
    ops.def(("npu_dsa_resident_dcp_plan_" + resident_plan_args +
             ", bool fused_remap, Tensor live_origins, Tensor(k!) selected_counts,"
             " int dcp_size, int dcp_rank) -> Tensor(h!)").c_str());
    ops.impl("npu_dsa_resident_dcp_plan_", torch::kPrivateUse1,
        &falcon_sparse::resident_sorted_plan_common_<true, true>);
    ops.def(("npu_dsa_resident_dcp_owner_plan_" + resident_plan_args +
             ", bool fused_remap, Tensor live_origins, Tensor(k!) selected_counts, int dcp_size, int dcp_rank,"
             " Tensor gathered) -> Tensor(h!)").c_str());
    ops.impl("npu_dsa_resident_dcp_owner_plan_", torch::kPrivateUse1,
        &falcon_sparse::resident_sorted_plan_common_<true, true, false, const at::Tensor&>);
    ops.def(("npu_dsa_resident_dcp_free_plan_" + resident_plan_args +
             ", bool fused_remap, Tensor live_origins, Tensor(k!) selected_counts,"
             " int dcp_size, int dcp_rank) -> Tensor(h!)").c_str());
    ops.impl("npu_dsa_resident_dcp_free_plan_", torch::kPrivateUse1,
        &falcon_sparse::resident_sorted_plan_common_<true, true, true>);
    ops.def(("npu_dsa_resident_dcp_owner_free_plan_" + resident_plan_args +
             ", bool fused_remap, Tensor live_origins, Tensor(k!) selected_counts, int dcp_size, int dcp_rank,"
             " Tensor gathered) -> Tensor(h!)").c_str());
    ops.impl("npu_dsa_resident_dcp_owner_free_plan_", torch::kPrivateUse1,
        &falcon_sparse::resident_sorted_plan_common_<true, true, true, const at::Tensor&>);
}
