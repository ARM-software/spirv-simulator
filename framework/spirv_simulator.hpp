#pragma once

#include <sys/types.h>
#ifndef ARM_SPIRV_SIMULATOR_HPP
#define ARM_SPIRV_SIMULATOR_HPP

#include <iostream>
#include <array>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <concepts>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <ankerl/unordered_dense.h>
#include <variant>
#include <vector>
#include <functional>
#include <type_traits>
#include <limits>
#include <stdexcept>
#include <queue>
#include <sstream>
#include <cassert>
#include <tuple>
#include <utility>

#ifdef DEBUG_BUILD
#define MAX_LOOP_COUNT 100
#else
#define MAX_LOOP_COUNT 10000
#endif

//  Flip SPIRV_HEADERS_PRESENT to 1 to auto‑pull the SPIR‑V-Headers from the environment.
#define SPV_ENABLE_UTILITY_CODE 1

#ifndef SPIRV_HEADERS_PRESENT
#define SPIRV_HEADERS_PRESENT 0
#endif
#if SPIRV_HEADERS_PRESENT
#include <spirv/unified1/spirv.hpp>
#else
#include "../external/SPIRV-Tools/external/spirv-headers/include/spirv/unified1/spirv.hpp"
#endif

#include "spirv-tools/libspirv.h"
#include "memory_flag_tracker.hpp"

namespace SPIRVSimulator
{

template <typename Key,
          typename Value,
          typename Hash = ankerl::unordered_dense::hash<Key>,
          typename KeyEqual = std::equal_to<Key>>
using UnorderedMap = ankerl::unordered_dense::map<Key, Value, Hash, KeyEqual>;

template <typename Key,
          typename Hash = ankerl::unordered_dense::hash<Key>,
          typename KeyEqual = std::equal_to<Key>>
using UnorderedSet = ankerl::unordered_dense::set<Key, Hash, KeyEqual>;

// Any result ID or pointer object ID in this set, can be treated as if it has
// any valid value for the given type
#define SPS_FLAG_IS_ARBITRARY              1
// Used for values that are uninitialized due to simulator assumptions
#define SPS_FLAG_UNINITIALIZED             2
// Signals that a value was written to memory, but it was not tracked by the memory flag tracker
// This implies that one or more of the input values used to generate the output value came from a uninitialized buffer
#define SPS_FLAG_VALUE_IS_UNTRACKED        4
// Used for values that are confirmed to be pbuffer pointer values
#define SPS_FLAG_IS_PBUFFER_PTR            8
// Used for values that contain or are affected by per-thread builtins (workgroup or vertex ids etc.)
#define SPS_FLAG_THREAD_SPECIFIC          16
// Used to track descriptor candidate values
#define SPS_FLAG_IS_DESCRIPTOR_CANDIDATE  32
// Used to track descriptor candidate values
#define SPS_FLAG_IS_DESCRIPTOR_BUFFER     64
// Used to mark pointer pointing to uninitialized bindings, these may be legal and needs special handling
#define SPS_FLAG_IS_UNINITIALIZED_BINDING 128
// Value/address belongs to a dense uniform-derived memory class. If one element
// is later proven, the persistent memory tracker may promote the whole class.
#define SPS_FLAG_UNIFORM_DERIVED_RANGE    256
// Used to mark pointers containing a signed-negative access-chain index
#define SPS_FLAG_HAS_NEGATIVE_INDEX       512

// Used to track metadata about value source chains
#define SPS_FLAG_IS_FLOAT_SOURCE        1
#define SPS_FLAG_IS_ARITHMETIC_SOURCE   2
#define SPS_FLAG_IS_INTERPOLATED_SOURCE 4


// Flags for the simulator, can be OR'ed into the flags argument on initialization

// If set, the simulator will crash when it encounters access to an incomplete buffer.
// If this is not set, access to such buffers will return the default value of the type.
#define ERROR_RAISE_ON_BUFFERS_INCOMPLETE 1
// If set, the simulator will print a bunch of valuable context whenever handled errors occur
#define ERROR_PRINT_CONTEXT               2

#ifdef NDEBUG

#define assertxc(msg)                      \
    do                                     \
    {                                      \
        if (flags_ & ERROR_PRINT_CONTEXT)\
        {                                  \
            PrintExecutionContext();       \
        }                                  \
        throw std::runtime_error("SPIR-V simulator: " msg);     \
    } while (0)

#define assertmc(exp, msg)                 \
    do                                     \
    {                                      \
        if (!(exp))                        \
        {                                  \
            if (flags_ & ERROR_PRINT_CONTEXT)\
            {                              \
                PrintExecutionContext();   \
            }                              \
            throw std::runtime_error("SPIR-V simulator: " msg); \
        }                                  \
    } while (0)

#else

#define assertxc(msg)                      \
    do                                     \
    {                                      \
        if (flags_ & ERROR_PRINT_CONTEXT)  \
        {                                  \
            PrintExecutionContext();       \
        }                                  \
        assert((void("SPIR-V simulator: "  msg), false)); \
    } while (0)

#define assertmc(exp, msg)                 \
    do                                     \
    {                                      \
        if (!(exp))                        \
        {                                  \
            if (flags_ & ERROR_PRINT_CONTEXT)\
            {                              \
                PrintExecutionContext();   \
            }                              \
            assert((void("SPIR-V simulator: " msg), exp)); \
        }                                  \
    } while (0)

#endif

// Used for descriptor loop tracking
struct PhiIncoming {
    uint32_t value_id;
    uint32_t parent_label;
};

// Used by tracing tools to pass in potential pbuffer candidates.
// This is optional but allows for easier remapping user side in most cases
struct PhysicalAddressCandidate
{
    uint64_t address;
    uint64_t offset;

    void* payload;

    // The simulator will set this if it encounters a physical address pointer matching the
    // metadata contained in this struct, thereby confirming there is indeed a pbuffer pointer
    // in a given buffer with these properties/values.
    bool verified = false;
};

struct DescriptorCandidate
{
    uint64_t address;
    uint64_t offset;

    uint32_t size_value_id;

    void* payload;
};


// ---------------------------------------------------------------------------
//  Input/output structure
//
//  This structure defines the shader inputs.
//  This must be populated and passed to the run(...) method to
//  populate the shader input values before and during execution.
//
//  The format of the data must be what the shader expects, eg. if a buffer is bound
//  to a binding with the std430 layout, the data in the byte vectors must obey the rules of
//  that layout

struct ElementwiseSourceState;
struct ElementwiseWriteback;
struct PhysicalAddressData;

// The following struct contains input values that should be populated by the user
//////////////////////////////////////////////////////////////////////
struct ComputeDispatchDimensions
{
    uint64_t x = 1;
    uint64_t y = 1;
    uint64_t z = 1;
};

struct ComputeLocalSize
{
    uint64_t x = 1;
    uint64_t y = 1;
    uint64_t z = 1;
    bool valid = false;
};

struct DrawInstances
{
    uint32_t first_instance;
    uint32_t instance_count;
};

struct DrawVertices
{
    uint32_t first_vertex;
    uint32_t vertex_count;
};

struct DrawParameters
{
    uint32_t base_instance;
    uint32_t base_vertex;
    uint32_t draw_index;
};

struct SimulationData
{
    // The SPIR-V ID of the entry point to use
    uint32_t entry_point_id = 0;
    // The OpName label (function name) of the entry point to use, takes priority over entry_point_id if it is set.
    std::string entry_point_op_name = "";

    // Data block pointer -> byte_offset_to_array -> array length (in number of elements)
    // The Data block pointer should be the void* -> uint64_t bitcast of a pointer matching one of
    // the bound buffers/data blocks in bindings, push_constants, specialization_constants or physical_address_buffers
    UnorderedMap<uint64_t, UnorderedMap<size_t, size_t>> rt_array_lengths;

    // SpecId -> byte offset
    // For each SpecID this should give the offset (in bytes) to the given specialization constant in
    // specialization_constants
    UnorderedMap<uint32_t, size_t> specialization_constant_offsets;
    const void*                          specialization_constants = nullptr;

    // The full binary push_constant Data block
    const void* push_constants = nullptr;

    // DescriptorSet -> Binding -> Data block
    UnorderedMap<uint64_t, UnorderedMap<uint64_t, void*>> bindings;

    // These can be provided by the user in order to properly initialize PhysicalStorageBuffer storage class values.
    // The keys here are uint64_t values who contain the bits in the physical address pointers seen on the GPU.
    // The value pair is the size of the buffer (in bytes) followed by the pointer to the Data block on the host side
    // (which should be a copy of the GPU side data)
    UnorderedMap<uint64_t, std::pair<size_t, void*>> physical_address_buffers;

    // Optional map of buffers to descriptor candidates in said buffers.
    // Any buffer that has the VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT set must have a corresponding entry here.
    // Unlike the PhysicalAddressCandidate map, the vector of DescriptorCandidate's can be empty, no errors will be raised if a descriptor is found without a candidate in this list.
    UnorderedMap<const void*, std::vector<DescriptorCandidate>> descriptor_candidates;

    // Dispatch dimensions for compute shaders. Local size is normally derived
    // from OpExecutionMode LocalSize/LocalSizeId when possible. The user still
    // needs to provide workgroup counts for range analysis.
    bool has_compute_num_workgroups = false;
    ComputeDispatchDimensions compute_num_workgroups;
    ComputeDispatchDimensions base_workgroups = { 0, 0, 0 };

    // InstanceIndex range for the current vertex draw, when known.
    std::optional<DrawInstances> draw_instances;

    // VertexIndex range for the current non-indexed vertex draw, when known.
    std::optional<DrawVertices> draw_vertices;

    // Dynamically uniform parameters for the current vertex draw, when known.
    std::optional<DrawParameters> draw_parameters;

    // Optional override. If valid is false, the simulator will derive local size
    // from the selected entry point's execution mode when the shader provides it.
    ComputeLocalSize compute_local_size;

    // Optional value, a unique identifier for the input shader.
    // If provided, this can allow the simulator to massively speed up simulation time
    // for cases where the same shader is dispatched multiple times throughout a session.
    uint64_t shader_id = UINT64_MAX;
};


// The following struct will contain output values that will be populated by the simulator
//////////////////////////////////////////////////////////////////////////
struct SimulationResults
{
    // Written to by the simulator
    UnorderedMap<const void*, std::vector<PhysicalAddressCandidate>> output_candidates;
    std::vector<PhysicalAddressData> physical_address_data;
    std::vector<ElementwiseWriteback> elementwise_writebacks;

    // Set to true if the simulator encountered a case that requires all threads in a dispatch to run in order to guarantee no pointers are missed
    bool full_dispatch_needed = false;

    // Set when a thread-specific nested pointer access could not be expanded into a complete set of source
    // pointer-table slots. This does not trigger full_dispatch_needed; consumers must explicitly choose a
    // read-side fallback such as full dispatch, segmented enumeration, or another heavier coverage path.
    bool read_side_pointer_coverage_incomplete = false;

    // Set to true if the simulator encounters a loop lasting longer than MAX_LOOP_COUNT iterations, this will cause it to abort the loop and continue (simulator will assume a hang due to invalid inputs)
    bool aborted_long_loop = false;

    // Set to true if any arbitrary data was written to external memory
    bool had_arbitrary_write = false;

    // Diagnostics for coverage-oriented arbitrary control-flow exploration.
    // These make it easy to confirm that a pathological shader is being
    // bounded by CFG coverage rather than by MAX_LOOP_COUNT.
    uint64_t speculative_fork_count = 0;
    uint64_t speculative_edges_covered = 0;
    uint64_t forced_arbitrary_loop_exit_count = 0;

    // Set to true if this shader wrote to an external target that can matter
    // for pointer/descriptor metadata analysis.
    bool had_relevant_side_effect = false;
};

struct InternalPersistentData
{
    // Used for internal optimization between dispatches, should never be touched by the user.
    // Any shader whose SimulationData shader ID is found here can be safely skipped
    bool IsUninteresting(uint64_t shader_id) const
    {
        std::lock_guard<std::mutex> lock(uninteresting_shaders_mutex);
        return uninteresting_shaders.contains(shader_id);
    }

    void MarkUninteresting(uint64_t shader_id)
    {
        std::lock_guard<std::mutex> lock(uninteresting_shaders_mutex);
        uninteresting_shaders.insert(shader_id);
    }

    bool MarkInvocationDependenceFallbackOpcodeReported(spv::Op opcode)
    {
        std::lock_guard<std::mutex> lock(invocation_dependence_fallback_mutex);
        return reported_invocation_dependence_fallback_opcodes.insert(opcode).second;
    }

private:
    mutable std::mutex uninteresting_shaders_mutex;
    std::set<uint64_t> uninteresting_shaders;
    std::mutex invocation_dependence_fallback_mutex;
    std::set<spv::Op> reported_invocation_dependence_fallback_opcodes;
};


// ---------------------------------------------------------------------------
// Output structure

enum BitLocation
{
    Constant,     // Constant embedded in the shader, offsets will be relative to the start of the SPIR-V binary code
    SpecConstant, // Spec constant, binding will be SpecId
    StorageClass  // storage_class specifies what block type we are dealing with
};

struct DataSourceBits
{
    /*
    Structure describing where a sequence of bits can be found that ended up being used to construct
    (or that was eventually interpreted as) a pointer pointing to data with the PhysicalStorageBuffer storage class
    */

    // Specifies where the data comes from
    BitLocation location;

    // If location is StorageClass, this holds the storage class
    spv::StorageClass storage_class;

    // The input source pointer this comes from
    const void* source_ptr = nullptr;

    // If the location is StorageClass and the pointer is located in a array of Block's
    // then this is the array index which holds the descriptor block containing the pointer
    uint64_t idx;

    // DescriptorSet ID when location is StorageClass. Unused otherwise
    uint64_t set_id;

    // Binding ID when location is StorageClass.
    // SpecId when location is SpecConstant.
    // Unused otherwise
    uint64_t binding_id;

    // Absolute byte offset into the containing buffer where the data is located
    // If location is Constant, then this will be the byte offset into the SPIR-V shader words input
    uint64_t byte_offset;

    // The bit offset from the byte offset where the data was stored
    uint64_t bit_offset;

    // Number of bits in the bit sequence
    uint64_t bitcount;

    // Bit offset into the final pointer where this data ended up
    uint64_t val_bit_offset;

    bool operator==(const DataSourceBits& other) const
    {
        return location == other.location && storage_class == other.storage_class && source_ptr == other.source_ptr &&
               idx == other.idx && set_id == other.set_id && binding_id == other.binding_id &&
               byte_offset == other.byte_offset && bit_offset == other.bit_offset && bitcount == other.bitcount &&
               val_bit_offset == other.val_bit_offset;
    }
};

struct DataSourceBitsHash
{
    using is_avalanching = void;

    static uint64_t Mix(uint64_t value) noexcept
    {
        value += 0x9e3779b97f4a7c15ull;
        value = (value ^ (value >> 30u)) * 0xbf58476d1ce4e5b9ull;
        value = (value ^ (value >> 27u)) * 0x94d049bb133111ebull;
        return value ^ (value >> 31u);
    }

    size_t operator()(const DataSourceBits& bits) const noexcept
    {
        uint64_t hash = Mix(static_cast<uint64_t>(bits.location));
        auto combine = [&hash](uint64_t value) {
            hash ^= Mix(value + 0x9e3779b97f4a7c15ull + (hash << 6u) + (hash >> 2u));
        };

        combine(static_cast<uint64_t>(bits.storage_class));
        combine(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(bits.source_ptr)));
        combine(bits.idx);
        combine(bits.set_id);
        combine(bits.binding_id);
        combine(bits.byte_offset);
        combine(bits.bit_offset);
        combine(bits.bitcount);
        combine(bits.val_bit_offset);
        return static_cast<size_t>(hash);
    }
};

struct PhysicalAddressRange
{
    MemoryFlagTracker::UniformDerivedClassId class_id = 0;
    std::shared_ptr<ElementwiseSourceState> elementwise_source;
};

// We return a vector of these.
// The bit_components vector contains data on where the bits that eventually
// become the pointer were read from.
struct PhysicalAddressData
{
    std::vector<DataSourceBits> bit_components;
    uint64_t                    raw_pointer_value = 0;

    // Present only for a compressed physical-address result. A nonzero class
    // id identifies optional persistent memory metadata, while ordered range
    // geometry and load-time bytes are owned by the shared source state.
    std::optional<PhysicalAddressRange> physical_address_range;

    bool HasValidPhysicalAddressRange() const;
};

// ---------------------------------------------------------------------------

struct Instruction
{
    spv::Op opcode;

    // word_count is the total number of words this instruction is composed of,
    // including the word holding the opcode + wordcount value.
    // This (along with the opcode above) is a redundant value as the first uint32 in words will also hold it,
    // but it is included/decoded here for ease-of-use and clarity
    uint16_t                  word_count;
    std::span<const uint32_t> words;
};

struct Type
{
    enum class Kind
    {
        Void,
        BoolT, // Because x11 headers have a macro called Bool
        Int,
        Float,
        Vector,
        Matrix,
        Array,
        Struct,
        Pointer,
        RuntimeArray,
        Image,
        Sampler,
        SampledImage,
        Opaque,
        NamedBarrier,
        AccelerationStructureKHR,
        RayQueryKHR,
        CooperativeMatrixKHR,
        TensorARM,
        GraphARM
    } kind;

    struct ScalarTypeData
    {
        uint32_t width;
        bool     is_signed;
    };
    struct VectorTypeData
    {
        uint32_t elem_type_id;
        uint32_t elem_count;
    };
    struct MatrixTypeData
    {
        uint32_t col_type_id;
        uint32_t col_count;
    };
    struct ArrayTypeData
    {
        uint32_t elem_type_id;
        uint32_t length_id;
    };
    struct PointerTypeData
    {
        uint32_t storage_class;
        uint32_t pointee_type_id;
    };
    struct ImageTypeData
    {
        uint32_t sampled_type_id;
        uint32_t dim;
        uint32_t depth;
        uint32_t arrayed;
        uint32_t multisampled;
        uint32_t sampled;
        uint32_t image_format;
    };
    struct SampledImageTypeData
    {
        uint32_t image_type_id;
    };
    struct OpaqueTypeData
    {
        uint32_t name;
    };
    struct StructTypeData
    {
        uint32_t id; // The issue here is that even having the same data layout, structs are different types
    };
    struct CooperativeMatrixTypeData
    {
        // A two-dimensional ordered collection of scalars
        // with memory spread across multiple shader invocations
        uint32_t component_type_id;
        uint32_t scope_id;
        uint32_t row_count_id;
        uint32_t col_count_id;
        uint32_t use_id;
    };
    struct TensorTypeData
    {
        uint32_t element_type_id;
        std::optional<uint32_t> rank_id;
        std::optional<uint32_t> shape_id;
    };
    struct GraphTypeData
    {
        uint32_t numInputs;
    };

    union
    {
        ScalarTypeData              scalar;
        VectorTypeData              vector;
        MatrixTypeData              matrix;
        ArrayTypeData               array;
        PointerTypeData             pointer;
        ImageTypeData               image;
        SampledImageTypeData        sampled_image;
        OpaqueTypeData              opaque;
        StructTypeData              structure;
        CooperativeMatrixTypeData   coopMatrix;
        TensorTypeData              tensor;
        GraphTypeData               graph;
    };
    Type() : kind(Kind::Void) { scalar = { 0, false }; }

    static Type BoolT()
    {
        Type t;
        t.kind   = Kind::BoolT;
        t.scalar = ScalarTypeData{ .width = 32, .is_signed = false };
        return t;
    }

    static Type Int(uint32_t width, bool is_signed)
    {
        Type t;
        t.kind   = Kind::Int;
        t.scalar = ScalarTypeData{ .width = width, .is_signed = is_signed };
        return t;
    }

    static Type Float(uint32_t width)
    {
        Type t;
        t.kind   = Kind::Float;
        t.scalar = ScalarTypeData{ .width = width, .is_signed = true };
        return t;
    }

    static Type Vector(uint32_t element_type_id, uint32_t element_count)
    {
        Type t;
        t.kind   = Kind::Vector;
        t.vector = VectorTypeData{ .elem_type_id = element_type_id, .elem_count = element_count };
        return t;
    }

    static Type Matrix(uint32_t column_type_id, uint32_t column_count)
    {
        Type t;
        t.kind   = Kind::Matrix;
        t.matrix = MatrixTypeData{ .col_type_id = column_type_id, .col_count = column_count };
        return t;
    }

    static Type CooperativeMatrix(uint32_t component_type_id, uint32_t scope_id,
                                  uint32_t row_count_id, uint32_t col_count_id, uint32_t use_id)
    {
        Type t;
        t.kind = Kind::CooperativeMatrixKHR;
        t.coopMatrix = CooperativeMatrixTypeData{
            .component_type_id = component_type_id,
            .scope_id = scope_id,
            .row_count_id = row_count_id,
            .col_count_id = col_count_id,
            .use_id = use_id
        };
        return t;
    }

    static Type Tensor(uint32_t element_type_id, std::optional<uint32_t> rank_id, std::optional<uint32_t> shape_id)
    {
        Type t;
        t.kind = Kind::TensorARM;
        t.tensor = TensorTypeData{
            .element_type_id = element_type_id,
            .rank_id = rank_id,
            .shape_id = shape_id,
        };
        return t;
    }

    static Type Graph(uint32_t num_inputs)
    {
        Type t;
        t.kind = Kind::GraphARM;
        t.graph = GraphTypeData{
            .numInputs = num_inputs,
        };
        return t;
    }

    static Type Struct()
    {
        Type t;
        t.kind         = Kind::Struct;
        t.structure.id = 0;
        return t;
    }

    static Type Struct(uint32_t struct_id)
    {
        Type t;
        t.kind         = Kind::Struct;
        t.structure.id = struct_id;
        return t;
    }

    static Type Array(uint32_t elem_type_id, uint32_t length_id)
    {
        Type t;
        t.kind  = Kind::Array;
        t.array = ArrayTypeData{ .elem_type_id = elem_type_id, .length_id = length_id };
        return t;
    }

    static Type RuntimeArray(uint32_t elem_type_id)
    {
        Type t;
        t.kind  = Kind::RuntimeArray;
        t.array = ArrayTypeData{ .elem_type_id = elem_type_id, .length_id = 0 };
        return t;
    }

    static Type Pointer(uint32_t storage_class, uint32_t pointee_type_id)
    {
        Type t;
        t.kind    = Kind::Pointer;
        t.pointer = PointerTypeData{ .storage_class = storage_class, .pointee_type_id = pointee_type_id };
        return t;
    }
};

struct AggregateV;
struct PointerV;
struct VectorV;
struct MatrixV;
struct SampledImageV;

using Value = std::variant<std::monostate,
                           uint64_t,
                           int64_t,
                           double,
                           std::shared_ptr<VectorV>,
                           std::shared_ptr<MatrixV>,
                           std::shared_ptr<AggregateV>,
                           PointerV,
                           SampledImageV>;

// Conservative integer/byte range metadata for values derived from compute
// builtins. The simulator still executes one invocation, but this records
// the dense range represented by the expression when that is known.
inline constexpr uint8_t kInvocationComponentX = 1u << 0;
inline constexpr uint8_t kInvocationComponentY = 1u << 1;
inline constexpr uint8_t kInvocationComponentZ = 1u << 2;

inline constexpr std::array<uint8_t, 3> kInvocationComponentMasks = {
    kInvocationComponentX,
    kInvocationComponentY,
    kInvocationComponentZ,
};

struct InvocationLinearizationInfo
{
    bool valid = false;

    // Value at the current dispatch origin. Workgroup coordinates are relative
    // to SimulationData::base_workgroups; local coordinates start at zero.
    int64_t value_at_dispatch_origin = 0;

    // value = value_at_dispatch_origin
    //       + dot(relative_workgroup_id, workgroup_coefficients)
    //       + dot(local_invocation_id, local_coefficients)
    std::array<int64_t, 3> workgroup_coefficients = { 0, 0, 0 };
    std::array<int64_t, 3> local_coefficients     = { 0, 0, 0 };
};

inline uint8_t GetInvocationAxisMask(const std::array<int64_t, 3>& coefficients)
{
    uint8_t mask = 0;
    for (uint32_t axis = 0; axis < coefficients.size(); ++axis)
    {
        if (coefficients[axis] != 0)
        {
            mask |= kInvocationComponentMasks[axis];
        }
    }
    return mask;
}

struct DenseValueRangeInfo
{
    bool     valid = false;
    bool     thread_dependent = false;
    bool     dense_range = false;
    uint64_t min = 0;
    uint64_t max = 0; // inclusive
    uint64_t stride = 1;

    InvocationLinearizationInfo invocation_linearization;
};

// Describes a scalar value in canonical compute-dispatch invocation order:
// value(ordinal) = first_value + ordinal * signed_step.
struct CanonicalInvocationSequence
{
    int64_t  first_value = 0;
    int64_t  signed_step = 0;
    uint64_t count       = 0;
    bool     one_to_one  = false;
};

// Describes pointer slots in canonical compute-dispatch invocation order:
// address(ordinal) = first_address + ordinal * byte_stride.
struct StridedElementSpan
{
    bool     valid         = false;
    uint64_t first_address = 0;
    int64_t  byte_stride   = 0;
    uint64_t count         = 0;
    uint64_t element_size  = 0;

    bool operator==(const StridedElementSpan&) const = default;
};

enum class ElementwiseSourceStorageKind
{
    // Source bytes remain in the external host-shadow slots.
    LazyHostShadow,

    // Load-time bytes have been materialized in canonical invocation order.
    PackedSnapshot,

    // The load-time bytes can no longer be consumed safely.
    Unavailable,
};

// One dynamic external-load version. The source geometry is immutable, while
// all exact metadata copies share the mutable CoW state below.
struct ElementwiseSourceState
{
    explicit ElementwiseSourceState(const StridedElementSpan& source_slots) : slots(source_slots) {}

    const StridedElementSpan slots;

    ElementwiseSourceStorageKind kind = ElementwiseSourceStorageKind::LazyHostShadow;

    // Used only for PackedSnapshot. Elements are tightly packed in canonical
    // invocation order, without source-slot padding.
    std::vector<std::byte> packed_snapshot;
};

// A completed invocation-ordered external-memory copy. The source description
// is captured when the store occurs and is not affected by later source-state
// transitions. Vulkan identity remains a consumer responsibility.
struct ElementwiseWriteback
{
    StridedElementSpan source_slots;
    StridedElementSpan destination;
    ElementwiseSourceStorageKind source_kind_at_write = ElementwiseSourceStorageKind::Unavailable;

    bool IsValid() const
    {
        return source_slots.valid && destination.valid &&
               source_slots.count == destination.count &&
               source_slots.element_size == destination.element_size;
    }
};

inline bool PhysicalAddressData::HasValidPhysicalAddressRange() const
{
    return raw_pointer_value == 0 &&
           physical_address_range.has_value() &&
           physical_address_range->elementwise_source != nullptr &&
           physical_address_range->elementwise_source->slots.valid;
}

// Exact relation between a loaded value's invocation-ordered source bytes and
// the corresponding persistent uniform-derived class view. These fields are
// propagated and cleared as one metadata unit.
struct ElementwiseRelationMetadata
{
    std::shared_ptr<ElementwiseSourceState> source;
    MemoryFlagTracker::UniformDerivedClassView uniform_derived_class_view;
};

// Describes the external host-shadow bytes that one write may modify. This is
// transient write-side state and is not retained in ValueMetadata.
struct ExternalWriteFootprint
{
    enum class Kind
    {
        ExactSpan,
        Unknown,
    };

    Kind kind = Kind::Unknown;
    StridedElementSpan span;
};

enum class InvocationDependence : uint8_t
{
    // The current implementation has not proved whether the value varies
    // across the invocation domain.
    Unknown,

    // Positively proved identical for every invocation represented by the
    // current simulation domain.
    Invariant,

    // Known, or conservatively classified, as potentially different between
    // invocations.
    Varying
};

struct SubobjectScalarRangeEntry
{
    // Logical subobject path relative to the current value root.
    // Examples: {0} -> struct member 0,
    //           {1,1} -> struct member 1 then vector component 1.
    std::vector<uint32_t> path;

    // Scalar range for the leaf reached by path.
    DenseValueRangeInfo value_range;
};

struct SubobjectInvocationDependenceEntry
{
    // Logical subobject path relative to the current value root.
    // Examples: {0} -> struct member 0,
    //           {1,1} -> struct member 1 then vector component 1.
    std::vector<uint32_t> path;

    InvocationDependence dependence = InvocationDependence::Unknown;
};

struct ValueMetadata
{
    uint64_t flags = 0;

    // Coarse value-range metadata for the current SSA result.
    // The representative concrete value itself is still stored in Value,
    // not in ValueMetadata.
    DenseValueRangeInfo value_range;

    // Optional per-component range metadata for vector/aggregate results.
    // component_ranges.empty() means there is no component-level metadata.
    // component_ranges[i].valid describes whether logical component i has a usable range.
    std::vector<DenseValueRangeInfo> component_ranges;

    // Optional scalar leaf metadata for nested aggregate subobjects.
    // This extends component_ranges to paths such as {member}, {member, component},
    // or deeper aggregate/member chains.
    std::vector<SubobjectScalarRangeEntry> subobject_scalar_ranges;

    // Invocation dependence summary for the complete current SSA value.
    InvocationDependence invocation_dependence = InvocationDependence::Unknown;

    // Optional invocation dependence for direct logical components of a
    // vector, matrix, array, or struct value.
    std::vector<InvocationDependence> component_invocation_dependence;

    // Optional invocation dependence for scalar leaves in nested aggregates.
    std::vector<SubobjectInvocationDependenceEntry> subobject_invocation_dependence;

    // For pointer values, this optionally describes the byte addresses covered
    // by a dense thread-dependent access chain.
    bool     address_range_valid = false;
    uint64_t address_range_min = 0;
    uint64_t address_range_max = 0; // inclusive byte address
    uint64_t address_range_stride = 1;
    uint64_t address_element_size = 0;

    // For pointer values, this optionally preserves the ordering between the
    // canonical invocation ordinal and the addressed element slot.
    StridedElementSpan strided_element_span;

    // For loaded values, this optionally records the exact source relation for
    // each canonical invocation.
    ElementwiseRelationMetadata elementwise_relation;
};

struct PointerV
{
    // Either an index (if the storage class is stored in internal heaps), or the actual pointer value
    // If it is a pointer, it always points to host memory, it must be remapped for pbuffer pointers to get the GPU
    // pointer
    uint64_t pointer_handle;

    // Flags related to the object this pointer points to, the full meta struct is redundant as the pointer keeps track of those values
    uint64_t pointee_flags;

    // The following two values refer to the base pointers type and result id.
    // Eg. a pointer created from OpAccessChain will keep these as they were in the base pointer.

    // The TypeID of this pointers base (not the pointee)
    uint32_t base_type_id;
    // The result ID of the instruction that made this pointer's base (if appliccable, this can be 0)
    uint32_t base_result_id;

    uint32_t storage_class;

    // If it points to a value inside a composite, aggregate or array value.
    // This is the indirection path within said value.
    std::vector<uint32_t> idx_path;
};

inline bool operator==(const PointerV& a, const PointerV& b)
{
  return a.pointer_handle == b.pointer_handle &&
         a.pointee_flags == b.pointee_flags && a.base_type_id == b.base_type_id &&
         a.base_result_id == b.base_result_id &&
         a.storage_class == b.storage_class && a.idx_path == b.idx_path;
}

struct PointerLocationKey
{
    uint32_t storage_class;
    uint32_t base_result_id;
    uint64_t pointer_handle;
    uint64_t byte_offset;
    std::vector<uint32_t> idx_path;

    bool operator==(const PointerLocationKey& other) const
    {
        return storage_class == other.storage_class &&
               base_result_id == other.base_result_id &&
               pointer_handle == other.pointer_handle &&
               byte_offset == other.byte_offset &&
               idx_path == other.idx_path;
    }
};

struct PointerLocationKeyHash
{
    using is_avalanching = void;

    static uint64_t Mix(uint64_t value) noexcept
    {
        value += 0x9e3779b97f4a7c15ull;
        value = (value ^ (value >> 30u)) * 0xbf58476d1ce4e5b9ull;
        value = (value ^ (value >> 27u)) * 0x94d049bb133111ebull;
        return value ^ (value >> 31u);
    }

    size_t operator()(const PointerLocationKey& key) const noexcept
    {
        uint64_t hash = Mix(key.storage_class);
        auto combine = [&hash](uint64_t value) {
            hash ^= Mix(value + 0x9e3779b97f4a7c15ull + (hash << 6u) + (hash >> 2u));
        };

        combine(key.base_result_id);
        combine(key.pointer_handle);
        combine(key.byte_offset);
        combine(key.idx_path.size());
        for (uint32_t idx : key.idx_path)
        {
            combine(idx);
        }

        return static_cast<size_t>(hash);
    }
};

struct StoredValueMetadataSnapshot
{
    DenseValueRangeInfo value_range;
    std::vector<DenseValueRangeInfo> component_ranges;
    std::vector<SubobjectScalarRangeEntry> subobject_scalar_ranges;

    // Store-time invocation-dependence proof. This is deliberately kept
    // separate from flags and range metadata and restored only through the
    // execution-time reaching-store path.
    InvocationDependence invocation_dependence = InvocationDependence::Unknown;
    std::vector<InvocationDependence> component_invocation_dependence;
    std::vector<SubobjectInvocationDependenceEntry> subobject_invocation_dependence;

    bool     address_range_valid = false;
    uint64_t address_range_min = 0;
    uint64_t address_range_max = 0;
    uint64_t address_range_stride = 1;
    uint64_t address_element_size = 0;

    // Whole-value canonical pointer ordering at the time of the store.
    StridedElementSpan strided_element_span;

    // Whole-value external source relation at the time of the store.
    ElementwiseRelationMetadata elementwise_relation;
};

struct StoredValueRecord
{
    // SSA result id of the value that was stored.
    uint32_t stored_result_id = 0;

    // Snapshot of the store target pointer at the moment of OpStore.
    // Used to match later loads and compute suffix-path projection.
    PointerV target_pointer;

    // Store-time snapshot of the stored value's non-flag metadata.
    // This is the authoritative source for load-time restore/projection,
    // so later logic does not need to look back at value_meta_[stored_result_id].
    StoredValueMetadataSnapshot stored_meta;
};

struct SampledImageV
{
    uint64_t image_handle;
    uint64_t sampler_handle;
};

inline bool operator==(const SampledImageV& a, const SampledImageV& b)
{
    return a.image_handle == b.image_handle && a.sampler_handle == b.sampler_handle;
}

struct VectorV
{
    std::vector<Value> elems;
    VectorV() = default;

    template <typename T>
    explicit VectorV(std::initializer_list<T> initializer_list)
    {
        elems.reserve(initializer_list.size());
        for (const auto& item : initializer_list)
        {
            elems.push_back(Value(item));
        }
    }
};

inline bool operator==(const VectorV& a, const VectorV& b)
{
    if (a.elems.size() != b.elems.size())
    {
        return false;
    }
    for (size_t i = 0; i < a.elems.size(); ++i)
    {
        if (!(a.elems[i] == b.elems[i]))
        {
            return false;
        }
    }
    return true;
}

struct MatrixV
{
    std::vector<Value> cols;
    MatrixV() = default;

    explicit MatrixV(std::initializer_list<Value> initializer_list) :
        cols(initializer_list.begin(), initializer_list.end())
    {}

    template <typename T>
    MatrixV(std::initializer_list<T> initializer_list, uint32_t cols_count)
    {
        cols.reserve(cols_count);

        uint32_t rows = initializer_list.size() / cols_count;

        for (uint32_t i = 0; i < cols_count; ++i)
        {
            cols.emplace_back(std::make_shared<VectorV>());
        }

        auto it = initializer_list.begin();
        for (uint32_t c = 0; c < cols_count; ++c)
        {
            auto& v = std::get<std::shared_ptr<VectorV>>(cols[c]);
            for (uint32_t r = 0; r < rows; ++r)
            {
                v->elems.push_back(*(it + r * cols_count + c));
            }
        }
    }
};

template <typename BinaryOp> requires std::is_invocable_r_v<SPIRVSimulator::Value, BinaryOp, SPIRVSimulator::Value, SPIRVSimulator::Value>
std::shared_ptr<MatrixV> MatrixElementWiseOp(std::shared_ptr<MatrixV>& lhs, std::shared_ptr<MatrixV>& rhs, BinaryOp& binary_op)
{
    if(lhs->cols.size() != rhs->cols.size()) return nullptr;
    uint32_t col_count = lhs->cols.size();

    std::shared_ptr<MatrixV> result_matrix = std::make_shared<MatrixV>();
    result_matrix->cols.reserve(lhs->cols.size());

    for (uint32_t col = 0; col < col_count; ++col)
    {
        std::shared_ptr<VectorV> lhs_vec = std::get<std::shared_ptr<VectorV>>(lhs->cols[col]);
        std::shared_ptr<VectorV> rhs_vec = std::get<std::shared_ptr<VectorV>>(rhs->cols[col]);

        if(lhs_vec->elems.size() != rhs_vec->elems.size()) return nullptr;
        uint32_t row_count = lhs_vec->elems.size();

        std::shared_ptr<VectorV> result_vec = std::make_shared<VectorV>();
        result_vec->elems.reserve(row_count);

        for (uint32_t row = 0; row < row_count; ++row)
        {
            result_vec->elems.push_back(binary_op(lhs_vec->elems[row], rhs_vec->elems[row]));
        }

        result_matrix->cols.push_back(result_vec);
    }

    return result_matrix;
}

inline bool operator==(const MatrixV& a, const MatrixV& b)
{
    if (a.cols.size() != b.cols.size())
    {
        return false;
    }
    for (size_t i = 0; i < a.cols.size(); ++i)
    {
        const auto& a_c = std::get<std::shared_ptr<VectorV>>(a.cols[i]);
        const auto& b_c = std::get<std::shared_ptr<VectorV>>(b.cols[i]);
        if (!(a_c && b_c))
        {
            return false;
        }
        if (!(*a_c == *b_c))
        {
            return false;
        }
    }
    return true;
}

struct AggregateV
{
    AggregateV() = default;
    explicit AggregateV(std::initializer_list<Value> initializer_list) :
        elems(initializer_list.begin(), initializer_list.end())
    {}
    std::vector<Value> elems;
}; // array or struct

inline bool operator==(const AggregateV& a, const AggregateV& b)
{
    if (a.elems.size() != b.elems.size())
    {
        return false;
    }
    for (size_t i = 0; i < a.elems.size(); ++i)
    {
        if (!(a.elems[i] == b.elems[i]))
        {
            return false;
        }
    }
    return true;
}

template <typename T>
concept Deref = requires(T t) { *t; };

template <typename T>
concept PointerT = std::is_pointer_v<T> || Deref<T>;

template <typename T>
concept ValueT = !PointerT<T>;

struct ValueComparator
{
    template <ValueT T>
    bool operator()(const T& a, const T& b) const
    {
        return a == b;
    }

    template <PointerT T>
    bool operator()(T a, T b) const
    {
        if (a && b)
            return *a == *b;
        return a == b;
    }

    template <typename A, typename B>
    bool operator()(const A&, const B&) const
    {
        return false;
    }
};

inline bool operator==(const Value& a, const Value& b)
{
    if (a.index() != b.index())
    {
        return false;
    }
    return std::visit(ValueComparator{}, a, b);
}

struct DecorationInfo
{
    spv::Decoration       kind;
    std::vector<uint32_t> literals;
};

void DecodeInstruction(std::span<const uint32_t>& program_words, Instruction& instruction);

template <class T>
void extract_bytes(std::vector<std::byte>& output, T input, size_t num_bits)
{
    if (sizeof(input) != 8)
    {
        throw std::runtime_error("SPIR-V simulator: extract_bytes called on type that is not 8 bytes");
    }

    std::array<std::byte, sizeof(T)> arr;

    std::memcpy(arr.data(), &input, sizeof(T));
    if (num_bits > 32)
    {
        output.insert(output.end(), arr.begin(), arr.end());
    }
    else
    {
        output.insert(output.end(), arr.begin(), arr.begin() + 4);
    }
}

template <typename T>
T ReverseBits(T value, unsigned bitWidth)
{
    assert(std::is_unsigned<T>::value &&
           "SPIR-V simulator: Can only reverse the bits in unsigned integer types, cast first");
    T result = 0;
    for (unsigned i = 0; i < bitWidth; ++i)
    {
        result <<= 1;
        result |= (value & 1);
        value >>= 1;
    }
    return result;
}

template <typename T>
T ArithmeticRightShiftUnsigned(T value, unsigned shift, unsigned bitWidth)
{
    assert(std::is_unsigned<T>::value &&
           "SPIR-V simulator: Can only arith shift the bits in unsigned integer types, cast first");

    if (shift == 0 || shift >= bitWidth)
        return value;

    T msb     = (value >> (bitWidth - 1)) & 1;
    T shifted = value >> shift;

    if (msb)
    {
        T mask = ((T(1) << shift) - 1) << (bitWidth - shift);
        shifted |= mask;
    }

    return shifted;
}

constexpr size_t CountBitsUInt(uint64_t value, size_t max_bits)
{
    size_t count = 0;

    while (max_bits)
    {
        count += (value & 1);
        value >>= 1;
        --max_bits;
    }

    return count;
}

// Bitcast can be very annoying to import on certain platforms, even if c++20 is supported
// Just do this for now, and we can replace this with the std::bit_cast version in the future
template <class To, class From>
typename std::enable_if_t<sizeof(To) == sizeof(From) && std::is_trivially_copyable_v<From> &&
                              std::is_trivially_copyable_v<To>,
                          To>
bit_cast(const From& src) noexcept
{
    To dst;
    std::memcpy(&dst, &src, sizeof(To));
    return dst;
}

// On x86 platforms, pointers are not 64bit
// This template should catch any reads from a pointer and safely convert it into x64 value
template <class To, class From>
typename std::enable_if_t<std::is_pointer_v<From> && std::is_integral_v<To> && sizeof(std::uintptr_t) < sizeof(To), To>
bit_cast(From p) noexcept
{
    return static_cast<To>(reinterpret_cast<std::uintptr_t>(p));
}

// On x86 platforms, pointers are not 64bit
// This template tries to convert uint64_t value to a readable pointer
// However, uint64_t value might not fit into a std::uintptr_t on x86
// In practice, should not happen
template <class To>
typename std::enable_if_t<std::is_pointer_v<To>, To> bit_cast(std::uint64_t v) noexcept
{
    if constexpr (sizeof(std::uintptr_t) < sizeof(std::uint64_t))
    {
        // On 32-bit, ensure no information would be lost.
        assert(v <= std::numeric_limits<uint32_t>::max() && "uint64_t value doesn't fit in uintptr_t");
    }
    return reinterpret_cast<To>(static_cast<std::uintptr_t>(v));
}

inline std::string read_instruction_literal(const Instruction& instruction,
                                             uint32_t start_word)
{
    std::vector<char> bytes;

    uint32_t word_index = start_word;
    while (word_index < instruction.word_count) {
        uint32_t word = instruction.words[word_index];

        for (int b = 0; b < 4; ++b) {
            uint8_t byte = static_cast<uint8_t>((word >> (8 * b)) & 0xFFu);
            if (byte == 0) {
                return std::string(bytes.begin(), bytes.end());
            }

            bytes.push_back(static_cast<char>(byte));
        }
        ++word_index;
    }

    std::cout << "SPIR-V simulator: WARNING: read_instruction_literal reached end of range without seeing NUL terminator\n" << std::endl;

    return std::string(bytes.begin(), bytes.end());;
}


/// Operand chain related code
static inline bool IsIdKind(spv_operand_type_t t) {
    switch (t) {
        case SPV_OPERAND_TYPE_TYPE_ID:
        case SPV_OPERAND_TYPE_RESULT_ID:
        case SPV_OPERAND_TYPE_ID:
        case SPV_OPERAND_TYPE_SCOPE_ID:
        case SPV_OPERAND_TYPE_MEMORY_SEMANTICS_ID:
            return true;
        default:
            return false;
    }
}

static inline uint32_t CountImageOperandsExtraWords(uint32_t mask) {
    uint32_t n = 0;
    if (mask & (1u << 0)) n += 1; // Bias
    if (mask & (1u << 1)) n += 1; // Lod
    if (mask & (1u << 2)) n += 2; // Grad
    if (mask & (1u << 3)) n += 1; // ConstOffset
    if (mask & (1u << 4)) n += 1; // Offset
    if (mask & (1u << 5)) n += 2; // ConstOffsets (minimum; adjust if you parse fully)
    if (mask & (1u << 6)) n += 1; // Sample
    if (mask & (1u << 7)) n += 1; // MinLod
    if (mask & (1u << 8)) n += 1; // MakeTexelAvailable
    if (mask & (1u << 9)) n += 1; // MakeTexelVisible
    return n; // others add 0
}

static inline uint32_t CountMemoryAccessExtraWords(uint32_t mask) {
    uint32_t n = 0;
    if (mask & (1u << 0)) n += 1; // Aligned -> alignment literal
    if (mask & (1u << 2)) n += 1; // MakePointerAvailable -> scope (literal or *_ID per grammar)
    if (mask & (1u << 3)) n += 1; // MakePointerVisible   -> scope (literal or *_ID per grammar)
    if (mask & (1u << 5)) n += 1; // KHR variants
    if (mask & (1u << 6)) n += 1;
    return n;
}

inline spv_result_t OnParsedHeader(void* user_data, spv_endianness_t endian, uint32_t magic, uint32_t version, uint32_t generator, uint32_t id_bound, uint32_t reserved) {
    (void)user_data;
    (void)endian;
    (void)magic;
    (void)version;
    (void)generator;
    (void)id_bound;
    (void)reserved;

    return SPV_SUCCESS;
}

struct ParseState {
    const uint32_t* module_words = nullptr;
    std::vector<std::vector<uint32_t>>*     out_table    = nullptr;
};

inline spv_result_t OnParsedInst(void* user, const spv_parsed_instruction_t* inst) {
    auto* st = static_cast<ParseState*>(user);

    std::vector<uint32_t> ids;

    uint32_t cursor = 1;

    for (uint16_t oi = 0; oi < inst->num_operands; ++oi) {
        const spv_parsed_operand_t& op = inst->operands[oi];
        const spv_operand_type_t& ot = op.type;

        if (ot == SPV_OPERAND_TYPE_ID)
        {
            ids.push_back(inst->words[cursor]);
        }

        if (IsIdKind(ot)) {
            cursor++;
            continue;
        }

        if (ot == SPV_OPERAND_TYPE_VARIABLE_ID) {
            while (cursor < inst->num_words) {
                ids.push_back(inst->words[cursor++]);
            }
            break;
        }

        if (ot == SPV_OPERAND_TYPE_OPTIONAL_IMAGE) {
            if (cursor < inst->num_words) {
                const uint32_t mask = inst->words[cursor++];
                cursor += CountImageOperandsExtraWords(mask);
            }
            continue;
        }

        if (ot == SPV_OPERAND_TYPE_OPTIONAL_MEMORY_ACCESS) {
            if (cursor < inst->num_words) {
                const uint32_t mask = inst->words[cursor++];
                cursor += CountMemoryAccessExtraWords(mask);
            }
            continue;
        }

        ++cursor;
    }

    st->out_table->emplace_back(std::move(ids));
    return SPV_SUCCESS;
}


/// Control flow
struct BlockInfo {
    uint32_t label = 0;                   // %label (from OpLabel result-id)
    std::vector<uint32_t> succs;          // CFG successors (label ids)
    uint32_t selection_merge = 0;         // %merge if this is a selection header
    uint32_t loop_merge = 0;              // %merge if this is a loop header (0 otherwise)
    uint32_t loop_continue = 0;           // %continue if this is a loop header
    std::vector<uint32_t> instruction_indices;
};

struct CFG {
    // Block id -> BlockInfo
    UnorderedMap<uint32_t, BlockInfo> blocks;
    // For reverse edges (optional but useful)
    UnorderedMap<uint32_t, std::vector<uint32_t>> preds;
    // Maintain function boundaries if you have multiple functions
    std::vector<uint32_t> block_order;    // in module order (optional)
};

struct LoopInfo {
    uint32_t header = 0;
    uint32_t merge = 0;
    uint32_t cont = 0;
    std::vector<uint32_t> blocks;             // excludes merge
    std::set<uint32_t> block_set;
};

LoopInfo BuildLoopRegion(const CFG& cfg, uint32_t header);


/// Main class
class SPIRVSimulator
{
  public:
    explicit SPIRVSimulator(const std::vector<uint32_t>& program_words,
                            MemoryFlagTracker*           memory_flag_tracker,
                            SimulationData*              simulation_data,
                            SimulationResults*           simulation_results,
                            InternalPersistentData*      persistent_data = nullptr,
                            bool                         verbose = false,
                            uint64_t                     flags = 0);

    // Actually interpret the SPIRV. If we return true, then this means we have to execute
    // every thread of the invokation.
    bool Run();

    std::set<std::string> unsupported_opcodes;
    std::set<uint32_t>    unsupported_opextinsts;

    virtual ~SPIRVSimulator() = default;

  protected:
    SPIRVSimulator() = default;

    bool done_             = false;
    bool is_execution_fork = false;

    // If true, the simulated shader wrote something to non-image external memory, or to a non-interpolated output
    bool has_buffer_writes_ = false;

    uint32_t num_result_ids_     = 0;
    uint64_t current_fork_index_ = 0;
    uint32_t current_heap_index_ = 1;

    // Parsing artefacts
    SimulationData*         simulation_data_;
    SimulationResults*      simulation_results_;
    InternalPersistentData* persistent_data_;
    MemoryFlagTracker*      memory_flag_tracker_;

    const void* shader_address = nullptr;


    // Contains entry point ID -> entry point OpName labels (labels may be
    // non-existent/empty)
    UnorderedMap<uint32_t, std::string>           entry_points_;
    UnorderedMap<uint32_t, spv::ExecutionModel>   entry_point_models_;
    UnorderedMap<uint32_t, ComputeLocalSize>       entry_point_local_sizes_;
    UnorderedMap<uint32_t, std::vector<size_t>>    entry_point_local_size_mode_instruction_indices_;
    ComputeLocalSize                               active_compute_local_size_;
    uint32_t                                       spirv_version_ = 0;
    std::vector<uint32_t>                               program_words_;
    std::span<const uint32_t>                           stream_;
    std::vector<Instruction>                            instructions_;
    std::vector<std::vector<uint32_t>>                  ids_per_instruction_;
    std::vector<uint32_t>                               block_label_per_instruction_;
    UnorderedMap<uint32_t, std::vector<uint32_t>> spec_instr_words_;
    UnorderedMap<uint32_t, Instruction>           spec_instructions_;
    static constexpr size_t kInvalidInstructionIndex = std::numeric_limits<size_t>::max();

    std::vector<size_t>                             result_id_to_inst_index_;
    UnorderedMap<uint32_t, Type>                  types_;
    UnorderedMap<uint32_t, std::vector<uint32_t>> struct_members_;
    UnorderedMap<uint32_t, uint32_t>              forward_type_declarations_; // Unused, consider removing this
    UnorderedMap<uint32_t, std::vector<DecorationInfo>>                               decorators_;
    // struct result_id -> struct member_literal -> array of Decoration
    UnorderedMap<uint32_t, UnorderedMap<uint32_t, std::vector<DecorationInfo>>> struct_decorators_;
    UnorderedMap<uint32_t, std::string>                                               extended_imports_;
    UnorderedMap<uint32_t, std::string>                                               string_literals_;

    Type               void_type_;

    // This maps SSA pointer result IDs to the most recent StoredValueRecord
    // written through them. It is the fast path for cases where a later read
    // reuses the exact same pointer result ID or an alias that forwards this
    // record through values_stored_.
    UnorderedMap<uint32_t, StoredValueRecord> values_stored_;

    // Same StoredValueRecord information as values_stored_, but keyed by the
    // resolved logical memory location instead of the SSA pointer ID. This is
    // used when a store and a later read reach the same object through
    // different OpAccessChain results or other pointer aliases.
    //
    // The key encodes storage class, base object, byte offset and access path
    // of the resolved target location.
    UnorderedMap<PointerLocationKey, StoredValueRecord, PointerLocationKeyHash> values_stored_by_memory_location_;

    // For OpFunctionCall results, the source IDs inside the callee are not
    // always safe to chase after returning, especially when locals/parameters
    // are reused by later calls. Cache the data-source trace at OpReturnValue
    // time for the concrete executed call.
    struct CachedCallReturnTrace
    {
        uint32_t property_flags = 0;
        std::vector<DataSourceBits> data_sources;
    };
    UnorderedMap<uint32_t, CachedCallReturnTrace> call_return_source_cache_;

    // Cache for expensive backwards data-source tracing. OpLoad backtracing
    // depends on the currently known reaching stores, so entries are tagged
    // with memory_trace_epoch_ and are discarded whenever the store/parameter
    // memory state changes. Empty results are cached too, since many traces
    // intentionally dead-end.
    uint64_t memory_trace_epoch_ = 0;

    enum class DataTraceRole
    {
        // The traced value contributes to the bits of the output value.
        // Value-property flags such as SPS_FLAG_IS_FLOAT_SOURCE propagate.
        RawValue,

        // The traced value contributes only to memory addressing/indexing.
        // Data sources are still collected, but value-property flags do not propagate.
        Address,

        // The traced value contributes only to control flow/selection.
        // Data sources are still collected, but value-property flags do not propagate.
        Control
    };

    struct SourceTraceCacheEntry
    {
        uint64_t memory_epoch = 0;
        uint32_t property_flags = 0;
        bool depends_on_memory = false;
        std::vector<DataSourceBits> data_sources;
    };

    struct SourceTraceCacheKey
    {
        uint32_t result_id  = 0;
        uint8_t  trace_role = 0;

        bool operator==(const SourceTraceCacheKey& other) const
        {
            return result_id == other.result_id && trace_role == other.trace_role;
        }
    };

    struct SourceTraceCacheKeyHash
    {
        size_t operator()(const SourceTraceCacheKey& key) const noexcept
        {
            uint64_t hash = static_cast<uint64_t>(key.result_id);
            hash ^= static_cast<uint64_t>(key.trace_role) + 0x9e3779b97f4a7c15ull + (hash << 6u) + (hash >> 2u);
            return static_cast<size_t>(hash);
        }
    };

    UnorderedMap<SourceTraceCacheKey, SourceTraceCacheEntry, SourceTraceCacheKeyHash> source_trace_cache_;
    size_t source_trace_cache_trim_cursor_ = 0;

    // Stores the last computed trace for each executed OpStore instruction.
    // This is not used for correctness; it is useful for diagnostics and keeps
    // the old per-OpStore trace retention separate from the result-id memoizer.
    UnorderedMap<size_t, std::vector<SourceTraceCacheEntry>> opstore_source_trace_cache_;

    // Debug only
    bool     verbose_ = false;
    uint64_t flags_   = 0;

    // Counts iterations per dynamic loop activation, used to abort infinite loops.
    UnorderedMap<uint64_t, uint64_t> branch_counters_;

    // These hold information about any pointers that reference physical storage
    // buffers
    std::vector<PointerV>                        physical_address_pointers_;
    std::vector<std::pair<PointerV, PointerV>>   pointers_to_physical_address_pointers_;
    UnorderedMap<uint32_t, DataSourceBits> data_source_bits_;

    // These hold information about descriptor buffer stuff
    // Descriptor writeout OpStore instruction id -> write counter for that writeout code
    UnorderedMap<uint32_t, uint32_t> merged_descriptor_write_count;

    // Control flow
    struct FunctionInfo
    {
        size_t                inst_index;
        size_t                first_inst_index;
        std::vector<uint32_t> parameter_ids_;
        std::vector<uint32_t> parameter_type_ids_;
    };
    struct ActiveLoop
    {
        uint32_t header = 0;
        uint32_t merge = 0;
        uint64_t activation_id = 0;
    };

    struct LoopExitTarget
    {
        uint32_t header = 0;
        uint32_t target = 0;
        uint64_t activation_id = 0;
    };

    // Arbitrary control flow is explored for coverage rather than by enumerating
    // every possible path combination. All execution forks share this object, so
    // a branch edge that was already covered by one path is not recursively
    // forked again from every other path.
    struct SpeculationEdgeKey
    {
        size_t instruction_index = 0;
        uint32_t target_label = 0;
        uint64_t function_invocation_id = 0;

        // Each tuple is (loop header, dynamic activation ID, iteration).
        // The iteration is canonicalized to zero for an arbitrary-controlled
        // loop, while the activation ID still keeps separate invocations apart.
        std::vector<std::tuple<uint32_t, uint64_t, uint64_t>> loop_iterations;

        bool operator<(const SpeculationEdgeKey& other) const
        {
            if (instruction_index != other.instruction_index)
            {
                return instruction_index < other.instruction_index;
            }
            if (target_label != other.target_label)
            {
                return target_label < other.target_label;
            }
            if (function_invocation_id != other.function_invocation_id)
            {
                return function_invocation_id < other.function_invocation_id;
            }
            return loop_iterations < other.loop_iterations;
        }
    };

    struct SpeculationContext
    {
        std::set<SpeculationEdgeKey> covered_edges;
        std::set<uint64_t> collapsed_loop_activations;
        uint64_t next_loop_activation_id = 1;
        uint64_t next_function_invocation_id = 1;
        uint64_t fork_count = 0;
        uint64_t forced_loop_exit_count = 0;
    };

    uint32_t                                   prev_defined_func_id_;
    UnorderedMap<uint32_t, FunctionInfo> funcs_;

    // Control flow graph of the whole program, used for loop detection and analysis
    CFG cfg_;
    UnorderedMap<uint32_t, LoopInfo> loops_;
    std::vector<ActiveLoop> loop_stack_;

    uint32_t prev_block_id_             = 0;
    uint32_t current_block_id_          = 0;
    uint32_t current_merge_block_id_    = 0;
    uint32_t current_continue_block_id_ = 0;

    // Execution-fork control. A fork re-executes the control-flow instruction
    // that created it, but takes forced_control_target_label_ without changing
    // the arbitrary condition value itself. fork_exit_block_id_ is fixed for
    // the lifetime of the fork, so nested OpSelectionMerge/OpLoopMerge
    // instructions cannot accidentally terminate an outer fork early.
    std::shared_ptr<SpeculationContext> speculation_context_;
    size_t   forced_control_instruction_index_ = kInvalidInstructionIndex;
    uint32_t forced_control_target_label_       = 0;
    uint32_t fork_exit_block_id_                = 0;

    // Forks inherit pointer-discovery history needed by the interpreter, but
    // only entries appended after the fork was created should be emitted into
    // that fork's SimulationResults.
    size_t pointer_pair_output_begin_ = 0;

    // Heaps & frames
    struct Frame
    {
        size_t   pc;
        uint32_t result_id;
        uint32_t func_heap_index;
        uint32_t caller_block_id;
        uint64_t speculation_invocation_id = 0;
        bool inherits_collapsed_control_flow = false;

        // Loop state belongs to a function invocation. Keeping the caller's
        // stack here prevents entry into a callee from looking like an exit
        // from every loop surrounding the call site.
        std::vector<ActiveLoop> caller_loop_stack;
    };

    std::vector<Frame> call_stack_;

    // result_id -> Value
    // UnorderedMap<uint32_t, Value> globals_;
    std::vector<Value> values_;
    std::vector<ValueMetadata> value_meta_;
    std::vector<Value> function_heap_;

    // Weak registration lets external writes observe live lazy sources
    // without extending their SSA metadata lifetime.
    std::vector<std::weak_ptr<ElementwiseSourceState>> active_elementwise_sources_;
    size_t next_elementwise_source_compaction_size_ = 64;

    // storage_class -> heap_index -> Heap Value for all non-function storage classes
    UnorderedMap<uint32_t, std::vector<Value>> heaps_;

    void BuildAllLoops()
    {
        for (const auto& [bid, bi] : cfg_.blocks) {
            if (bi.loop_merge) {
                loops_.emplace(bid, BuildLoopRegion(cfg_, bid));
            }
        }
    }

    std::shared_ptr<MatrixV> matrixMulAdd(uint32_t mat_A_id, uint32_t mat_B_id, uint32_t mat_C_id, uint32_t result_type_id, bool saturate_accumulate=false);

    uint64_t GetUIntScalarValue(uint32_t result_id) const;
    const std::byte* FindSpecializationOverrideData(uint32_t spec_id) const;
    std::optional<ComputeLocalSize> TryDeriveComputeLocalSizeFromWorkgroupSizeBuiltin(uint32_t entry_point_function_id) const;
    void DeriveActiveComputeLocalSize(uint32_t entry_point_function_id);
    void SetConstantInvocationDependence(uint32_t result_id);
    void CopyNonFlagValueMetadata(uint32_t target_rid, uint32_t source_rid);
    void CopyWholeObjectStridedElementSpan(uint32_t target_rid, uint32_t source_rid);
    void CopyWholeObjectElementwiseRelation(uint32_t target_rid, uint32_t source_rid);
    void CopyInvocationDependenceMetadata(uint32_t target_rid, uint32_t source_rid);
    void FinalizeExternalLoadInvocationDependence(uint32_t result_id, uint32_t pointer_id);
    void PropagateBitcastInvocationDependence(uint32_t    result_id,
                                              uint32_t    operand_id,
                                              const Type& result_type,
                                              const Type& operand_type);
    bool IsUnsignedDivisorNonZero(uint32_t divisor_id) const;
    bool IsUnsignedDivisorComponentNonZero(uint32_t divisor_id, uint32_t component) const;
    void AppendSubobjectScalarRangesFromValue(std::vector<SubobjectScalarRangeEntry>& dst, const std::vector<uint32_t>& prefix, uint32_t source_id) const;
    void AppendSubobjectInvocationDependenceFromValue(
        std::vector<SubobjectInvocationDependenceEntry>& dst,
        const std::vector<uint32_t>&                     prefix,
        uint32_t                                         source_id) const;
    void AppendUniformSubobjectInvocationDependenceForType(
        std::vector<SubobjectInvocationDependenceEntry>& dst,
        const std::vector<uint32_t>&                     prefix,
        uint32_t                                         type_id,
        InvocationDependence                             dependence) const;
    void EraseSubobjectScalarRangesByPrefix(std::vector<SubobjectScalarRangeEntry>& entries, const std::vector<uint32_t>& prefix) const;
    void EraseSubobjectInvocationDependenceByPrefix(std::vector<SubobjectInvocationDependenceEntry>& entries, std::span<const uint32_t> prefix) const;
    bool TryBuildVectorShuffleComponentRanges(uint32_t result_id, uint32_t vec1_id, uint32_t vec2_id, const Instruction& instruction);
    void BuildVectorShuffleInvocationDependence(uint32_t           result_id,
                                                uint32_t           vec1_id,
                                                uint32_t           vec2_id,
                                                const Instruction& instruction);
    StoredValueMetadataSnapshot MakeStoredValueMetadataSnapshot(uint32_t value_id) const;
    bool StoredTargetsOverlap(const PointerV& lhs, const PointerV& rhs) const;
    void InvalidateOverlappingStoredValues(const PointerV& stored_pointer);
    bool TryFindReachingStoreForPointer(const PointerV& pointer, uint32_t pointer_id, StoredValueRecord& out_record) const;
    bool TryComputeProjectionPath(const PointerV& target_pointer, const PointerV& read_pointer, std::vector<uint32_t>& out_suffix_path) const;
    bool TryProjectAggregateSubobjectValueRange(uint32_t result_id,
                                                const std::vector<DenseValueRangeInfo>& source_component_ranges,
                                                const std::vector<SubobjectScalarRangeEntry>& source_subobject_ranges,
                                                const std::vector<uint32_t>& selected_path);
    void ProjectAggregateSubobjectInvocationDependence(uint32_t                     result_id,
                                                       const ValueMetadata&         source_meta,
                                                       const std::vector<uint32_t>& selected_path);
    bool TrySetBuiltinValueAndMetadata(uint32_t result_id, const PointerV& pointer, uint32_t type_id);
    bool TryGetFixedNonNegativeIntegerScalar(uint32_t result_id, uint64_t& out_value) const;
    bool TryGetInvocationAffineOperand(uint32_t operand_id, InvocationLinearizationInfo& out) const;
    bool TryPropagateBinaryInvocationAffineAdd(uint32_t lhs_id,
                                               uint32_t rhs_id,
                                               InvocationLinearizationInfo& out) const;
    bool TryPropagateBinaryInvocationAffineSub(uint32_t lhs_id,
                                               uint32_t rhs_id,
                                               InvocationLinearizationInfo& out) const;
    bool TryBuildRangeFromInvocationAffine(const InvocationLinearizationInfo& affine,
                                           const Type& result_type,
                                           bool thread_dependent,
                                           DenseValueRangeInfo& out_range) const;
    bool TryPropagateBinaryInvocationAffineMul(uint32_t lhs_id,
                                               uint32_t rhs_id,
                                               InvocationLinearizationInfo& out) const;
    void PropagateBinaryRangeAdd(uint32_t result_id, uint32_t lhs_id, uint32_t rhs_id);
    void PropagateBinaryRangeSub(uint32_t result_id, uint32_t lhs_id, uint32_t rhs_id);
    void PropagateBinaryRangeMul(uint32_t result_id, uint32_t lhs_id, uint32_t rhs_id);
    void PropagateBinaryRangeDiv(uint32_t result_id, uint32_t lhs_id, uint32_t rhs_id);
    void PropagateBinaryRangeMod(uint32_t result_id, uint32_t lhs_id, uint32_t rhs_id);
    void PropagateElementwiseBinaryInvocationDependence(uint32_t result_id, uint32_t lhs_id, uint32_t rhs_id);
    void PropagateElementwiseUnsignedDivModInvocationDependence(uint32_t result_id, uint32_t dividend_id, uint32_t divisor_id);
    bool TryGetRuntimeArrayLength(const PointerV& runtime_array_pointer, uint64_t& out_length) const;

    struct DenseAccessChainIndexSelection
    {
        size_t              dynamic_index_path_position = 0;
        DenseValueRangeInfo dynamic_index_range;
    };

    struct DenseAccessChainIndexAnalysis
    {
        InvocationDependence dependence = InvocationDependence::Invariant;
        bool index_roles_proven = false;
        std::optional<DenseAccessChainIndexSelection> dense_selection;
    };

    struct DenseAccessChainAddressRange
    {
        uint64_t min_address  = 0;
        uint64_t max_address  = 0;
        uint64_t byte_stride  = 1;
        uint64_t element_size = 0;
    };

    DenseAccessChainIndexAnalysis AnalyzeDenseAccessChainIndexes(
        std::span<const uint32_t> index_ids,
        size_t                    result_path_size) const;
    bool TryProveDenseAccessChainTypedLayout(const PointerV&            result_pointer,
                                             size_t                     dynamic_index_path_position,
                                             const DenseValueRangeInfo& dynamic_index_range) const;
    bool TryBuildDenseAccessChainAddressRange(const PointerV&               result_pointer,
                                              uint32_t                      result_pointee_type_id,
                                              size_t                        dynamic_index_path_position,
                                              const DenseValueRangeInfo&    dynamic_index_range,
                                              DenseAccessChainAddressRange& out_range) const;
    bool HasUniquePhysicalAddressBacking(uint64_t min_address,
                                         uint64_t max_address,
                                         uint64_t element_size) const;
    bool TrySetDenseAccessChainAddressRange(
        const Instruction&              instruction,
        const PointerV&                 result_pointer,
        DenseAccessChainIndexSelection* out_dynamic_index_selection = nullptr);
    bool TryQueueDenseReadSidePbufferPointers(
        uint32_t                              result_id,
        const PointerV&                       representative_slot_pointer,
        const DenseAccessChainIndexSelection& dynamic_index_selection);
    // Returns whether a value of this type can carry data relevant to handle or buffer-device-address tracking
    // when written to externally visible memory.
    // Write-side consumers use this to avoid dense-range fallback for unrelated payloads such as
    // floating-point application data.
    bool CanWriteValueTypeCarryHandlePayload(const Type& type) const;
    [[nodiscard]] static std::optional<CanonicalInvocationSequence>
    TryCollapseToCanonicalInvocationSequence(const DenseValueRangeInfo&       range,
                                              const ComputeDispatchDimensions& num_workgroups,
                                              const ComputeLocalSize&          local_size);
    bool TrySetCanonicalStridedElementSpan(uint32_t                           result_id,
                                           const CanonicalInvocationSequence& sequence);
    bool TryCreateLazyElementwiseSource(uint32_t result_id, const StridedElementSpan& slots);
    void RecomputeElementwiseSourceCompactionThreshold();
    void MaybeCompactElementwiseSourceRegistry();
    bool TryGetExternalWriteSpan(uint32_t pointer_id, StridedElementSpan& out_span) const;
    ExternalWriteFootprint BuildExternalWriteFootprint(uint32_t pointer_id, const PointerV& pointer) const;
    static bool ActualElementBytesOverlap(const StridedElementSpan& lhs, const StridedElementSpan& rhs);
    void InvalidateUniformDerivedClasses(const ExternalWriteFootprint& destination);
    static void InvalidateElementwiseSourceState(ElementwiseSourceState& source);
    bool MaterializeElementwiseSource(ElementwiseSourceState& source);
    // Common outcome for compressed operations over a proven canonical
    // invocation domain. Callers decide whether Incomplete requires write-side
    // full dispatch or read-side coverage fallback.
    enum class CompressedOperationResult
    {
        NotApplicable,
        Complete,
        Incomplete,
    };
    void PrepareElementwiseSourcesBeforeExternalWrite(const ExternalWriteFootprint& write);
    CompressedOperationResult TryCompressedElementwiseExternalStore(uint32_t pointer_id, uint32_t object_id);
    CompressedOperationResult TryCompressedFixedValueExternalStore(uint32_t pointer_id, uint32_t object_id);
    CompressedOperationResult TryPublishElementwisePhysicalAddressResult(uint32_t operand_id,
                                                                        uint64_t expected_element_size);
    CompressedOperationResult MaybePromoteUniformDerivedPointerView(uint32_t operand_id,
                                                                   uint64_t expected_element_size);
    bool HasKnownMultiInvocationCoverage(const ValueMetadata& metadata) const;
    void HandleElementwisePhysicalAddressResult(uint32_t operand_id, uint64_t expected_element_size);

    virtual void on_loop_begin(uint32_t header);
    virtual void on_loop_exit (uint32_t header);
    virtual void on_loop_iteration(uint32_t header);
    virtual void OnEnterBlockHandleLoops();

    // Handlers used by the OpExtInst handler
    // Implementation of the operations in the GLSL extended set
    void GLSLExtHandler(uint32_t                         type_id,
                        uint32_t                         result_id,
                        uint32_t                         instruction_literal,
                        const std::span<const uint32_t>& operand_words);

    // Helpers
    bool HasInstructionForResultId(uint32_t result_id) const
    {
        return result_id < result_id_to_inst_index_.size() &&
               result_id_to_inst_index_[result_id] != kInvalidInstructionIndex;
    }

    size_t GetInstructionIndexForResultId(uint32_t result_id) const
    {
        assert(HasInstructionForResultId(result_id));
        return result_id_to_inst_index_[result_id];
    }

    void SetInstructionIndexForResultId(uint32_t result_id, size_t instruction_index)
    {
        if (result_id >= result_id_to_inst_index_.size())
        {
            result_id_to_inst_index_.resize(result_id + 1, kInvalidInstructionIndex);
        }

        result_id_to_inst_index_[result_id] = instruction_index;
        num_result_ids_ = std::max(num_result_ids_, result_id + 1);
    }

    virtual void DecodeHeader();
    virtual void ParseAll();
    virtual void Validate() const;
    virtual void BuildCFGFromWords();
    virtual void InitializeIdOpsTable() {
        ParseState parse_state = { program_words_.data(), &ids_per_instruction_ };

        spv_context   ctx  = spvContextCreate(SPV_ENV_UNIVERSAL_1_6);
        spv_diagnostic diag = nullptr;

        // calls OnParsedInst once per instruction.
        spvBinaryParse(
            ctx,
            &parse_state,
            program_words_.data(),
            program_words_.size(),
            OnParsedHeader,
            OnParsedInst,
            &diag
        );

        spvDiagnosticDestroy(diag);
        spvContextDestroy(ctx);
    };
    virtual bool ExecuteInstruction(const Instruction&, bool dummy_exec = false);
    virtual void ExecuteInstructions();
    virtual void CreateExecutionFork(const SPIRVSimulator& source,
                                     size_t                control_instruction_index,
                                     uint32_t              forced_target_label,
                                     uint32_t              fork_exit_block_id,
                                     SimulationResults*    fork_simulation_results);
    virtual void ExecuteSpeculativeFork(size_t control_instruction_index,
                                        uint32_t target_label,
                                        uint32_t fork_exit_block_id);
    virtual void MergeSimulationResults(const SimulationResults& fork_results);
    virtual bool ConsumeForcedControlTarget(size_t control_instruction_index, uint32_t& target_label);
    virtual bool IsUnderCollapsedControlFlow() const;
    virtual uint32_t GetStructuredMergeBlock(uint32_t block_id) const;
    virtual SpeculationEdgeKey MakeSpeculationEdgeKey(size_t control_instruction_index,
                                                      uint32_t target_label) const;
    virtual bool BlockDominatesLoopContinue(const LoopInfo& loop, uint32_t block_id) const;
    virtual std::optional<LoopExitTarget>
        GetInnermostLoopExitTarget(const std::vector<uint32_t>& targets) const;
    virtual void PrintExecutionContext() const;

    virtual std::string  GetValueString(const Value&) const;
    virtual std::string  GetTypeString(const Type&) const;
    virtual void         PrintInstructionOperandChainVisiting(size_t pc, UnorderedSet<uint32_t>& visiting) const;
    virtual void         PrintInstructionOperandChain(size_t pc) const;
    virtual void         PrintInstruction(const Instruction&) const;
    virtual void         HandleUnimplementedOpcode(const Instruction&);
    virtual Value        MakeScalar(uint32_t type_id, const uint32_t*& words) const;
    virtual Value        MakeDefault(uint32_t type_id, const uint32_t** initial_data = nullptr);
    virtual Value        MakeNullValue(uint32_t result_id, uint32_t type_id);
    virtual uint64_t     RemapHostToPhysicalPointer(uint64_t host_pointer) const;
    virtual const std::byte* RemapPhysicalToHostPointer(uint64_t physical_pointer) const;
    void                 MarkRelevantWrite(const PointerV& ptr);
    [[nodiscard]] virtual bool                 WritePointer(const PointerV& ptr, const Value& value);
    [[nodiscard]] virtual std::optional<Value> ReadPointer(const PointerV& ptr);
    virtual const Value& GetValue(uint32_t result_id) const;
    virtual uint64_t     GetArrayLength(uint32_t length_id) const;
    virtual void         SetValue(uint32_t result_id, const Value& value, bool clear_meta=true);
    virtual const Type&  GetTypeByTypeId(uint32_t type_id) const;
    virtual const Type&  GetTypeByResultId(uint32_t result_id) const;
    virtual uint32_t         GetIntegerWidthByResultId(uint32_t result_id) const;
    virtual uint32_t     GetTypeID(uint32_t result_id) const;
    virtual void         WriteValue(std::byte* external_pointer, uint32_t type_id, const Value& value) const;
    virtual void         ReadWords(const std::byte* external_pointer, uint32_t type_id, std::vector<uint32_t>& buffer_data) const;
    virtual uint64_t     GetPointerOffset(const PointerV& pointer_value) const;

    virtual std::pair<std::byte*, uint64_t> ResolvePointerV(const PointerV& pointer_value) const;

    virtual size_t   CountSetBits(const Value& value, uint32_t type_id, bool* is_arbitrary) const;
    virtual size_t   GetBitsizeOfType(uint32_t type_id) const;
    virtual uint32_t GetTargetPointerType(const PointerV& pointer) const;
    virtual size_t   GetBitsizeOfTargetType(const PointerV& pointer) const;
    virtual void     GetBaseTypeIDs(uint32_t type_id, std::vector<uint32_t>& output) const;
    virtual bool     IsMemberOfStruct(uint32_t member_id, uint32_t& struct_id, uint32_t& member_literal) const;
    virtual uint32_t GetMatrixColumnStride(uint32_t matrix_type_id) const;

    virtual std::vector<DataSourceBits> FindDataSourcesFromResultID(uint32_t result_id, uint32_t* property_flags = nullptr);
    virtual std::vector<DataSourceBits> FindDataSourcesFromResultIDImpl(uint32_t result_id, uint32_t* property_flags, UnorderedSet<uint32_t>& visiting, bool* trace_depends_on_memory = nullptr, DataTraceRole trace_role = DataTraceRole::RawValue);
    virtual void                        InvalidateDataSourceTraceCache();
    virtual void                        TrimDataSourceTraceCache();
    virtual bool                        HasDecorator(uint32_t result_id, spv::Decoration decorator) const;
    virtual bool                        HasDecorator(uint32_t result_id, uint32_t member_id, spv::Decoration decorator) const;
    virtual uint32_t GetDecoratorLiteral(uint32_t result_id, spv::Decoration decorator, size_t literal_offset = 0) const;
    virtual uint32_t GetDecoratorLiteral(uint32_t result_id, uint32_t member_id, spv::Decoration decorator, size_t literal_offset = 0) const;

    virtual bool IsLoopCounterPhi(uint32_t candidate_id) const;
    virtual uint32_t DeriveDescriptorSizeID(const Instruction& condition_instruction) const;

    virtual bool ValueIsArbitrary(uint32_t result_id) const {
        return value_meta_[result_id].flags & SPS_FLAG_IS_ARBITRARY;
    };
    virtual bool PointeeValueIsArbitrary(const PointerV& pointer) const {
        return pointer.pointee_flags & SPS_FLAG_IS_ARBITRARY;
    };

    virtual bool ValueIsThreadSpecific(uint32_t result_id) const {
        return value_meta_[result_id].flags & SPS_FLAG_THREAD_SPECIFIC;
    };

    virtual bool ValueHoldsPbufferPtr(uint32_t result_id) const {
        return value_meta_[result_id].flags & SPS_FLAG_IS_PBUFFER_PTR;
    };
    virtual bool PointeeValueHoldsPbufferPtr(const PointerV& pointer) const {
        return pointer.pointee_flags & SPS_FLAG_IS_PBUFFER_PTR;
    };

    virtual void SetHoldsPbufferPtr(uint32_t result_id) {
        value_meta_[result_id].flags |= SPS_FLAG_IS_PBUFFER_PTR;
    };
    virtual void ClearHoldsPbufferPtr(uint32_t result_id) {
        value_meta_[result_id].flags &= ~SPS_FLAG_IS_PBUFFER_PTR;
    };

    virtual void SetIsArbitrary(uint32_t result_id) {
        value_meta_[result_id].flags |= SPS_FLAG_IS_ARBITRARY;
    };
    virtual void ClearIsArbitrary(uint32_t result_id) {
        value_meta_[result_id].flags &= ~SPS_FLAG_IS_ARBITRARY;
    };

    virtual void SetIsThreadSpecific(uint32_t result_id) {
        value_meta_[result_id].flags |= SPS_FLAG_THREAD_SPECIFIC;
    };
    virtual void ClearIsThreadSpecific(uint32_t result_id) {
        value_meta_[result_id].flags &= ~SPS_FLAG_THREAD_SPECIFIC;
    };

    virtual bool PointerIsDescriptorBuffer(const void* potential_ptr, uint64_t offset) const {
        (void)offset;
        if (simulation_data_->descriptor_candidates.find(potential_ptr) != simulation_data_->descriptor_candidates.end())
        {
            return true;
        }
        return false;
    };

    virtual bool PointerIsDescriptorBuffer(const PointerV& pointer_value) const {
        const void* potential_raw_ptr = bit_cast<const void*>(pointer_value.pointer_handle);
        if (simulation_data_->descriptor_candidates.find(potential_raw_ptr) != simulation_data_->descriptor_candidates.end())
        {
            return true;
        }
        return false;
    };

    virtual bool PointeeValueIsDescriptorBuffer(const PointerV& pointer) const {
        return pointer.pointee_flags & SPS_FLAG_IS_DESCRIPTOR_BUFFER;
    };

    virtual void TransferFlags(uint32_t target_rid, uint32_t source_rid) {
        value_meta_[target_rid].flags |= value_meta_[source_rid].flags;
    };

    virtual void TransferFlags(uint32_t result_id, uint64_t flags) {
      value_meta_[result_id].flags |= flags;
    };

    virtual void TransferFlagsToPointee(PointerV& pointer, uint32_t result_id) {
        pointer.pointee_flags |= value_meta_[result_id].flags;
    };
    virtual void TransferFlagsToPointee(uint32_t pointer_id, uint32_t result_id) {
        std::get<PointerV>(values_[pointer_id]).pointee_flags |= value_meta_[result_id].flags;
    };
    virtual void TransferFlagsFromPointee(uint32_t result_id, const PointerV& pointer) {
        value_meta_[result_id].flags |= pointer.pointee_flags;
    };

    virtual void ExtractFlags(uint32_t result_id, uint64_t& out_meta) const {
      out_meta |= value_meta_[result_id].flags;
    };

    virtual void SetFlags(uint32_t result_id, uint64_t flag) {
        value_meta_[result_id].flags |= flag;
    };
    virtual void SetFlagsPointee(PointerV& pointer, uint64_t flags) {
        pointer.pointee_flags |= flags;
    };
    virtual void SetFlagsPointee(uint32_t pointer_id, uint64_t flags) {
        std::get<PointerV>(values_[pointer_id]).pointee_flags |= flags;
    };
    virtual uint64_t GetFlags(uint32_t result_id) const {
        return value_meta_[result_id].flags;
    };

    virtual void OverrideFlagsPointee(PointerV& pointer, uint32_t result_id) {
        pointer.pointee_flags = value_meta_[result_id].flags;
    };
    virtual void OverrideFlagsPointee(uint32_t pointer_id, uint32_t result_id) {
        std::get<PointerV>(values_[pointer_id]).pointee_flags = value_meta_[result_id].flags;
    };

    virtual bool HasFlags(uint32_t result_id, uint64_t flags) const {
        return value_meta_[result_id].flags & flags;
    };
    virtual bool HasFlagsPointee(const PointerV& pointer, uint64_t flags) const {
        return pointer.pointee_flags & flags;
    };

    virtual Value CopyValue(const Value& value) const;

    virtual std::vector<Value>& Heap(uint32_t sc)
    {
        if (sc == spv::StorageClass::StorageClassFunction)
        {
            return function_heap_;
        }
        else
        {
            return heaps_[sc];
        }
    };

    virtual uint32_t HeapAllocate(uint32_t sc, const Value& init)
    {
        auto& heap = Heap(sc);

        // Index 0 has special meaning, keep a dummy value there
        if (heap.size() == 0)
        {
            heap.push_back(std::monostate{});
        }

        uint32_t return_index = heap.size();
        if (sc == spv::StorageClass::StorageClassFunction)
        {
            return_index = current_heap_index_;

            if (heap.size() <= current_heap_index_)
            {
                heap.push_back(init);
            }
            else
            {
                heap[return_index] = init;
            }

            current_heap_index_ += 1;
        }
        else
        {
            heap.push_back(init);
        }

        return return_index;
    }

    // Opcode handlers, 97/498 implemented for SPIR-V 1.6
    void T_Void(const Instruction&);
    void T_Bool(const Instruction&);
    void T_Int(const Instruction&);
    void T_Float(const Instruction&);
    void T_Vector(const Instruction&);
    void T_Matrix(const Instruction&);
    void T_Array(const Instruction&);
    void T_Struct(const Instruction&);
    void T_Pointer(const Instruction&);
    void T_ForwardPointer(const Instruction&);
    void T_RuntimeArray(const Instruction&);
    void T_Function(const Instruction&);
    void T_Image(const Instruction&);
    void T_Sampler(const Instruction&);
    void T_SampledImage(const Instruction&);
    void T_Opaque(const Instruction&);
    void T_NamedBarrier(const Instruction&);
    void T_AccelerationStructureKHR(const Instruction&);
    void T_RayQueryKHR(const Instruction&);
    void T_CooperativeMatrixKHR(const Instruction&);
    void T_TensorARM(const Instruction&);
    void T_GraphARM(const Instruction&);
    void Op_EntryPoint(const Instruction&);
    void Op_ExtInstImport(const Instruction&);
    void Op_String(const Instruction&);
    void Op_Constant(const Instruction&);
    void Op_ConstantComposite(const Instruction&);
    void Op_CompositeConstruct(const Instruction&);
    void Op_Variable(const Instruction&);
    void Op_ImageTexelPointer(const Instruction&);
    void Op_Load(const Instruction&);
    void Op_CopyObject(const Instruction&);
    void Op_CopyLogical(const Instruction&);
    void Op_Store(const Instruction&);
    void Op_AccessChain(const Instruction&);
    void Op_Function(const Instruction&);
    void Op_FunctionEnd(const Instruction&);
    void Op_FunctionCall(const Instruction&);
    void Op_Label(const Instruction&);
    void Op_Branch(const Instruction&);
    void Op_BranchConditional(const Instruction&);
    void Op_Return(const Instruction&);
    void Op_ReturnValue(const Instruction&);
    void Op_INotEqual(const Instruction&);
    void Op_FAdd(const Instruction&);
    void Op_ExtInst(const Instruction&);
    void Op_SelectionMerge(const Instruction&);
    void Op_FMul(const Instruction&);
    void Op_LoopMerge(const Instruction&);
    void Op_IAdd(const Instruction&);
    void Op_ISub(const Instruction&);
    void Op_LogicalNot(const Instruction&);
    void Op_Capability(const Instruction&);
    void Op_Extension(const Instruction&);
    void Op_MemoryModel(const Instruction&);
    void Op_MemoryBarrier(const Instruction&);
    void Op_ExecutionMode(const Instruction&);
    void Op_ExecutionModeId(const Instruction&);
    void Op_Source(const Instruction&);
    void Op_SourceExtension(const Instruction&);
    void Op_Name(const Instruction&);
    void Op_MemberName(const Instruction&);
    void Op_Line(const Instruction&);
    void Op_Decorate(const Instruction&);
    void Op_MemberDecorate(const Instruction&);
    void Op_SpecConstant(const Instruction&);
    void Op_SpecConstantOp(const Instruction&);
    void Op_SpecConstantComposite(const Instruction&);
    void Op_SpecConstantFalse(const Instruction&);
    void Op_SpecConstantTrue(const Instruction&);
    void Op_ArrayLength(const Instruction&);
    void Op_UGreaterThanEqual(const Instruction&);
    void Op_Phi(const Instruction&);
    void Op_ConvertUToF(const Instruction&);
    void Op_ConvertSToF(const Instruction&);
    void Op_FDiv(const Instruction&);
    void Op_FSub(const Instruction&);
    void Op_DPdx(const Instruction&);
    void Op_DPdy(const Instruction&);
    void Op_DPdxFine(const Instruction&);
    void Op_DPdyFine(const Instruction&);
    void Op_DPdxCoarse(const Instruction&);
    void Op_DPdyCoarse(const Instruction&);
    void Op_Fwidth(const Instruction&);
    void Op_VectorTimesScalar(const Instruction&);
    void Op_SLessThan(const Instruction&);
    void Op_Dot(const Instruction&);
    void Op_FOrdGreaterThan(const Instruction&);
    void Op_FOrdGreaterThanEqual(const Instruction&);
    void Op_FOrdEqual(const Instruction&);
    void Op_FOrdNotEqual(const Instruction&);
    void Op_FUnordNotEqual(const Instruction&);
    void Op_CompositeExtract(const Instruction&);
    void Op_Bitcast(const Instruction&);
    void Op_IMul(const Instruction&);
    void Op_ConvertUToPtr(const Instruction&);
    void Op_UDiv(const Instruction&);
    void Op_UMod(const Instruction&);
    void Op_SMod(const Instruction&);
    void Op_SRem(const Instruction&);
    void Op_ULessThan(const Instruction&);
    void Op_ConstantTrue(const Instruction&);
    void Op_ConstantFalse(const Instruction&);
    void Op_ConstantNull(const Instruction&);
    void Op_AtomicIAdd(const Instruction&);
    void Op_AtomicISub(const Instruction&);
    void Op_AtomicExchange(const Instruction&);
    void Op_Select(const Instruction&);
    void Op_IEqual(const Instruction&);
    void Op_VectorShuffle(const Instruction&);
    void Op_CompositeInsert(const Instruction&);
    void Op_Transpose(const Instruction&);
    void Op_SampledImage(const Instruction&);
    void Op_ImageSampleImplicitLod(const Instruction&);
    void Op_ImageSampleDrefImplicitLod(const Instruction&);
    void Op_ImageSampleExplicitLod(const Instruction&);
    void Op_ImageSampleDrefExplicitLod(const Instruction&);
    void Op_ImageFetch(const Instruction&);
    void Op_ImageGather(const Instruction&);
    void Op_ImageRead(const Instruction&);
    void Op_ImageWrite(const Instruction&);
    void Op_ImageQuerySize(const Instruction&);
    void Op_ImageQuerySizeLod(const Instruction&);
    void Op_ImageQueryLevels(const Instruction&);
    void Op_FNegate(const Instruction&);
    void Op_MatrixTimesScalar(const Instruction&);
    void Op_MatrixTimesVector(const Instruction&);
    void Op_UGreaterThan(const Instruction&);
    void Op_FOrdLessThan(const Instruction&);
    void Op_FOrdLessThanEqual(const Instruction&);
    void Op_ShiftRightLogical(const Instruction&);
    void Op_ShiftLeftLogical(const Instruction&);
    void Op_BitwiseOr(const Instruction&);
    void Op_BitwiseAnd(const Instruction&);
    void Op_Not(const Instruction&);
    void Op_Switch(const Instruction&);
    void Op_All(const Instruction&);
    void Op_Any(const Instruction&);
    void Op_BitCount(const Instruction&);
    void Op_Kill(const Instruction&);
    void Op_TerminateInvocation(const Instruction&);
    void Op_Unreachable(const Instruction&);
    void Op_Undef(const Instruction&);
    void Op_VectorTimesMatrix(const Instruction&);
    void Op_ULessThanEqual(const Instruction&);
    void Op_SLessThanEqual(const Instruction&);
    void Op_SGreaterThanEqual(const Instruction&);
    void Op_SGreaterThan(const Instruction&);
    void Op_SDiv(const Instruction&);
    void Op_SNegate(const Instruction&);
    void Op_LogicalEqual(const Instruction& instruction);
    void Op_LogicalNotEqual(const Instruction& instruction);
    void Op_LogicalOr(const Instruction&);
    void Op_LogicalAnd(const Instruction&);
    void Op_MatrixTimesMatrix(const Instruction&);
    void Op_IsNan(const Instruction&);
    void Op_IsInf(const Instruction&);
    void Op_FunctionParameter(const Instruction&);
    void Op_EmitVertex(const Instruction&);
    void Op_EndPrimitive(const Instruction&);
    void Op_EmitMeshTasksEXT(const Instruction&);
    void Op_SetMeshOutputsEXT(const Instruction&);
    void Op_UConvert(const Instruction&);
    void Op_SConvert(const Instruction&);
    void Op_FConvert(const Instruction&);
    void Op_Image(const Instruction&);
    void Op_ConvertFToS(const Instruction&);
    void Op_ConvertFToU(const Instruction&);
    void Op_FRem(const Instruction&);
    void Op_FMod(const Instruction&);
    void Op_AtomicAnd(const Instruction&);
    void Op_AtomicOr(const Instruction&);
    void Op_AtomicXor(const Instruction&);
    void Op_AtomicUMax(const Instruction&);
    void Op_AtomicSMax(const Instruction&);
    void Op_AtomicUMin(const Instruction&);
    void Op_BitReverse(const Instruction&);
    void Op_BitwiseXor(const Instruction&);
    void Op_ControlBarrier(const Instruction&);
    void Op_ShiftRightArithmetic(const Instruction&);
    void Op_GroupNonUniformAll(const Instruction&);
    void Op_GroupNonUniformAny(const Instruction&);
    void Op_GroupNonUniformBallot(const Instruction&);
    void Op_GroupNonUniformBallotBitCount(const Instruction&);
    void Op_GroupNonUniformBroadcastFirst(const Instruction&);
    void Op_GroupNonUniformElect(const Instruction&);
    void Op_GroupNonUniformFAdd(const Instruction&);
    void Op_GroupNonUniformFMax(const Instruction&);
    void Op_GroupNonUniformFMin(const Instruction&);
    void Op_GroupNonUniformIAdd(const Instruction&);
    void Op_GroupNonUniformShuffle(const Instruction&);
    void Op_GroupNonUniformShuffleXor(const Instruction&);
    void Op_GroupNonUniformUMax(const Instruction&);
    void Op_GroupNonUniformUMin(const Instruction&);
    void Op_GroupNonUniformBitwiseAnd(const Instruction&);
    void Op_GroupNonUniformQuadSwap(const Instruction&);
    void Op_RayQueryGetIntersectionBarycentricsKHR(const Instruction&);
    void Op_RayQueryGetIntersectionTriangleVertexPositionsKHR(const Instruction&);
    void Op_RayQueryGetIntersectionFrontFaceKHR(const Instruction&);
    void Op_RayQueryGetIntersectionGeometryIndexKHR(const Instruction&);
    void Op_RayQueryGetIntersectionInstanceCustomIndexKHR(const Instruction&);
    void Op_RayQueryGetIntersectionInstanceIdKHR(const Instruction&);
    void Op_RayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR(const Instruction&);
    void Op_RayQueryGetIntersectionPrimitiveIndexKHR(const Instruction&);
    void Op_RayQueryGetIntersectionTKHR(const Instruction&);
    void Op_RayQueryGetIntersectionTypeKHR(const Instruction&);
    void Op_RayQueryGetIntersectionObjectToWorldKHR(const Instruction&);
    void Op_RayQueryGetIntersectionWorldToObjectKHR(const Instruction&);
    void Op_RayQueryConfirmIntersectionKHR(const Instruction&);
    void Op_RayQueryGetIntersectionObjectRayDirectionKHR(const Instruction&);
    void Op_RayQueryGetIntersectionObjectRayOriginKHR(const Instruction&);
    void Op_RayQueryGetWorldRayDirectionKHR(const Instruction&);
    void Op_RayQueryInitializeKHR(const Instruction&);
    void Op_RayQueryProceedKHR(const Instruction&);
    void Op_TraceRayKHR(const Instruction&);
    void Op_ExecuteCallableKHR(const Instruction&);
    void Op_DecorateString(const Instruction&);
    void Op_ReportIntersectionKHR(const Instruction&);
    void Op_IgnoreIntersectionKHR(const Instruction&);
    void Op_TerminateRayKHR(const Instruction&);
    void Op_CooperativeMatrixLoadKHR(const Instruction&);
    void Op_CooperativeMatrixStoreKHR(const Instruction&);
    void Op_CooperativeMatrixLengthKHR(const Instruction&);
    void Op_CooperativeMatrixMulAddKHR(const Instruction&);
    void Op_TensorReadARM(const Instruction&);
    void Op_TensorWriteARM(const Instruction&);
    void Op_TensorQuerySizeARM(const Instruction&);
    void Op_GraphConstantARM(const Instruction&);
    void Op_GraphEntryPointARM(const Instruction&);
    void Op_GraphARM(const Instruction&);
    void Op_GraphInputARM(const Instruction&);
    void Op_GraphSetOutputARM(const Instruction&);
    void Op_GraphEndARM(const Instruction&);
};

} // namespace SPIRVSimulator

#endif
