#include "spirv_simulator.hpp"
#include "checked_arithmetic.hpp"
#include "util.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <bit>
#include <climits>
#include <cstdint>
#include <iomanip>
#include <memory>
#include <ostream>
#include <type_traits>
#include <variant>
#include <sstream>

#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wunused-variable"

namespace SPIRVSimulator
{

constexpr uint32_t kWordCountShift = 16u;
constexpr uint32_t kOpcodeMask     = 0xFFFFu;
const std::string  execIndent      = "                      # ";
constexpr uint64_t kMaxDenseReadSidePointerSlots = 65536u;

#ifdef DEBUG_BUILD
static bool MarkInvocationDependenceFallbackOpcodeReported(
    InternalPersistentData* persistent_data, spv::Op opcode)
{
    if (persistent_data)
    {
        return persistent_data->MarkInvocationDependenceFallbackOpcodeReported(opcode);
    }

    // Some clients process one trace per process without supplying
    // InternalPersistentData. Keep their diagnostics trace-wide rather than
    // repeating the same opcode for every simulator/shader instance.
    static std::mutex process_mutex;
    static std::set<spv::Op> process_reported_opcodes;
    std::lock_guard<std::mutex> lock(process_mutex);
    return process_reported_opcodes.insert(opcode).second;
}
#endif

static inline bool PathStartsWith(std::span<const uint32_t> path, std::span<const uint32_t> prefix)
{
    return (path.size() >= prefix.size()) && std::equal(prefix.begin(), prefix.end(), path.begin());
}

static InvocationDependence CombineInvocationDependence(InvocationDependence lhs, InvocationDependence rhs)
{
    if (lhs == InvocationDependence::Varying || rhs == InvocationDependence::Varying)
    {
        return InvocationDependence::Varying;
    }

    if (lhs == InvocationDependence::Invariant && rhs == InvocationDependence::Invariant)
    {
        return InvocationDependence::Invariant;
    }

    return InvocationDependence::Unknown;
}

static InvocationDependence SummarizeInvocationDependence(std::span<const InvocationDependence> components)
{
    if (components.empty())
    {
        return InvocationDependence::Unknown;
    }

    InvocationDependence summary = InvocationDependence::Invariant;
    for (InvocationDependence component : components)
    {
        summary = CombineInvocationDependence(summary, component);
    }
    return summary;
}

static InvocationDependence GetDirectComponentInvocationDependence(const ValueMetadata& metadata, uint32_t component)
{
    if (component < metadata.component_invocation_dependence.size())
    {
        return metadata.component_invocation_dependence[component];
    }

    if (metadata.invocation_dependence == InvocationDependence::Invariant)
    {
        return InvocationDependence::Invariant;
    }

    return InvocationDependence::Unknown;
}

static bool TryGetSubobjectInvocationDependence(
    std::span<const SubobjectInvocationDependenceEntry> entries,
    std::span<const uint32_t> path,
    InvocationDependence& out_dependence)
{
    for (const auto& entry : entries)
    {
        if (entry.path.size() != path.size()) { continue; }
        if (!std::equal(entry.path.begin(), entry.path.end(), path.begin())) { continue; }
        out_dependence = entry.dependence;
        return true;
    }
    return false;
}

static inline uint16_t FloatToHalfBits(float value)
{
	uint32_t bits      = bit_cast<uint32_t>(value);
	uint32_t sign      = (bits >> 16) & 0x8000u;
	uint32_t exponent  = (bits >> 23) & 0xffu;
	uint32_t mantissa  = bits & 0x7fffffu;

	if (exponent == 0xffu)
	{
		uint32_t half_mantissa = mantissa >> 13;
		if (mantissa != 0 && half_mantissa == 0)
		{
			half_mantissa = 1;
		}
		return static_cast<uint16_t>(sign | 0x7c00u | half_mantissa);
	}

	int32_t half_exponent = static_cast<int32_t>(exponent) - 127 + 15;
	if (half_exponent >= 31)
	{
		return static_cast<uint16_t>(sign | 0x7c00u);
	}

	if (half_exponent <= 0)
	{
		if (half_exponent < -10)
		{
			return static_cast<uint16_t>(sign);
		}

		mantissa |= 0x800000u;
		uint32_t shift         = static_cast<uint32_t>(14 - half_exponent);
		uint32_t half_mantissa = mantissa >> shift;
		uint32_t remainder     = mantissa & ((1u << shift) - 1u);
		uint32_t halfway       = 1u << (shift - 1u);
		if (remainder > halfway || (remainder == halfway && (half_mantissa & 1u)))
		{
			++half_mantissa;
		}

		return static_cast<uint16_t>(sign | half_mantissa);
	}

	uint32_t half_mantissa = mantissa >> 13;
	uint32_t remainder     = mantissa & 0x1fffu;
	if (remainder > 0x1000u || (remainder == 0x1000u && (half_mantissa & 1u)))
	{
		++half_mantissa;
		if (half_mantissa == 0x400u)
		{
			half_mantissa = 0;
			++half_exponent;
			if (half_exponent >= 31)
			{
				return static_cast<uint16_t>(sign | 0x7c00u);
			}
		}
	}

	return static_cast<uint16_t>(sign | (static_cast<uint32_t>(half_exponent) << 10) | half_mantissa);
}

static inline float HalfBitsToFloat(uint16_t value)
{
	uint32_t sign     = (static_cast<uint32_t>(value) & 0x8000u) << 16;
	uint32_t exponent = (static_cast<uint32_t>(value) >> 10) & 0x1fu;
	uint32_t mantissa = static_cast<uint32_t>(value) & 0x03ffu;
	uint32_t bits;

	if (exponent == 0)
	{
		if (mantissa == 0)
		{
			bits = sign;
		}
		else
		{
			int32_t normalized_exponent = -14;
			while ((mantissa & 0x0400u) == 0)
			{
				mantissa <<= 1;
				--normalized_exponent;
			}
			mantissa &= 0x03ffu;
			bits = sign | (static_cast<uint32_t>(normalized_exponent + 127) << 23) | (mantissa << 13);
		}
	}
	else if (exponent == 0x1fu)
	{
		bits = sign | 0x7f800000u | (mantissa << 13);
	}
	else
	{
		bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
	}

	return bit_cast<float>(bits);
}

static inline uint64_t MaskToWidth(uint64_t value, uint32_t width)
{
	if (width >= 64)
	{
		return value;
	}

	return value & ((uint64_t(1) << width) - 1);
}

static inline int64_t SignExtendToInt64(uint64_t value, uint32_t width)
{
	value = MaskToWidth(value, width);
	if (width == 0 || width >= 64)
	{
		return bit_cast<int64_t>(value);
	}

	uint64_t sign_bit = uint64_t(1) << (width - 1);
	if (value & sign_bit)
	{
		value |= ~((uint64_t(1) << width) - 1);
	}

	return bit_cast<int64_t>(value);
}

static inline uint64_t GetIntegerBits(const Value& value)
{
	if (std::holds_alternative<uint64_t>(value))
	{
		return std::get<uint64_t>(value);
	}

	return bit_cast<uint64_t>(std::get<int64_t>(value));
}

static inline constexpr bool SPIRVIsFloatOp(spv::Op op)
{
    switch (op) {
        // ---- Floating-point arithmetic ----
        case spv::Op::OpFNegate:
        case spv::Op::OpFAdd:
        case spv::Op::OpFSub:
        case spv::Op::OpFMul:
        case spv::Op::OpFDiv:
        case spv::Op::OpFRem:
        case spv::Op::OpFMod:
            return true;

        // ---- Float conversions ----
        case spv::Op::OpConvertFToS:
        case spv::Op::OpConvertFToU:
        case spv::Op::OpUConvert:
        case spv::Op::OpSConvert:
        case spv::Op::OpFConvert:
        case spv::Op::OpQuantizeToF16:
            return true;

        default:
            return false;
    }
}

static inline constexpr bool SPIRVIsArithmeticOp(spv::Op op)
{
    switch (op) {
        // ---- Integer arithmetic ----
        case spv::Op::OpSNegate:
        case spv::Op::OpIAdd:
        case spv::Op::OpISub:
        case spv::Op::OpIMul:
        case spv::Op::OpUDiv:
        case spv::Op::OpSDiv:
        case spv::Op::OpUMod:
        case spv::Op::OpSRem:
        case spv::Op::OpSMod:
            return true;

        // ---- Floating-point arithmetic (duplicated for clarity) ----
        case spv::Op::OpFNegate:
        case spv::Op::OpFAdd:
        case spv::Op::OpFSub:
        case spv::Op::OpFMul:
        case spv::Op::OpFDiv:
        case spv::Op::OpFRem:
        case spv::Op::OpFMod:
            return true;

        // ---- Bitwise operations (counts as arithmetic) ----
        case spv::Op::OpShiftRightLogical:
        case spv::Op::OpShiftRightArithmetic:
        case spv::Op::OpShiftLeftLogical:
        case spv::Op::OpBitwiseOr:
        case spv::Op::OpBitwiseXor:
        case spv::Op::OpBitwiseAnd:
            return true;

        default:
            return false;
    }
}

static inline constexpr bool IsRelationalIntCompare(spv::Op op)
{
    switch (op) {
        case spv::Op::OpULessThan:
        case spv::Op::OpSLessThan:
        case spv::Op::OpUGreaterThan:
        case spv::Op::OpSGreaterThan:
        case spv::Op::OpULessThanEqual:
        case spv::Op::OpSLessThanEqual:
        case spv::Op::OpUGreaterThanEqual:
        case spv::Op::OpSGreaterThanEqual:
        case spv::Op::OpIEqual:
        case spv::Op::OpINotEqual:
            return true;
        default:
            return false;
    }
}

static inline constexpr bool IsConstantLikeOpcode(spv::Op opcode)
{
    switch (opcode)
    {
        case spv::Op::OpConstantTrue:
        case spv::Op::OpConstantFalse:
        case spv::Op::OpConstant:
        case spv::Op::OpConstantComposite:
        case spv::Op::OpConstantSampler:
        case spv::Op::OpConstantNull:
        case spv::Op::OpSpecConstantTrue:
        case spv::Op::OpSpecConstantFalse:
        case spv::Op::OpSpecConstant:
        case spv::Op::OpSpecConstantComposite:
        case spv::Op::OpSpecConstantOp:
            return true;
        default:
            return false;
    }
}

void DecodeInstruction(std::span<const uint32_t>& program_words, Instruction& instruction)
{
    /*
    Decodes an instruction from the given span stream.

    Will update the input stream so it points to the start of the next opcode.
    The results are written to the input instruction.
    */
    uint32_t first         = program_words.front();
    instruction.word_count = first >> kWordCountShift;
    instruction.opcode     = (spv::Op)(first & kOpcodeMask);

    assertm(instruction.word_count && instruction.word_count <= program_words.size(), "Bad instruction size");

    instruction.words = program_words.first(instruction.word_count);
    program_words     = program_words.subspan(instruction.word_count);
}

static std::vector<PhiIncoming> GetPhiIncoming(const Instruction& phi)
{
    std::vector<PhiIncoming> incoming;
    const uint32_t wc = phi.word_count;
    if (wc > 3)
    {
        incoming.reserve((wc - 3) / 2);
    }

    // Start at operand index 3 (value,label pairs)
    for (uint32_t i = 3; i + 1 < wc; i += 2) {
        PhiIncoming inc;
        inc.value_id     = phi.words[i + 0];
        inc.parent_label = phi.words[i + 1];
        incoming.push_back(inc);
    }

    return incoming;
}

constexpr const char* StorageClassName(spv::StorageClass sc)
{
    switch (sc) {
        case spv::StorageClassUniformConstant: return "UniformConstant";
        case spv::StorageClassInput: return "Input";
        case spv::StorageClassUniform: return "Uniform";
        case spv::StorageClassOutput: return "Output";
        case spv::StorageClassWorkgroup: return "Workgroup";
        case spv::StorageClassTaskPayloadWorkgroupEXT: return "TaskPayloadWorkgroupEXT";
        case spv::StorageClassCrossWorkgroup: return "CrossWorkgroup";
        case spv::StorageClassPrivate: return "Private";
        case spv::StorageClassFunction: return "Function";
        case spv::StorageClassGeneric: return "Generic";
        case spv::StorageClassPushConstant: return "PushConstant";
        case spv::StorageClassAtomicCounter: return "AtomicCounter";
        case spv::StorageClassImage: return "Image";
        case spv::StorageClassStorageBuffer: return "StorageBuffer";
        default: return "UnknownStorageClass";
    }
}

bool SPIRVSimulator::IsLoopCounterPhi(uint32_t candidate_id) const
{
    /*
    This function tries to detect if a OpPhi instruction is used for the common loop counter pattern in spirv-code
    generated using the khronos tools to compile it from higher level languages.
    */
    const Instruction& def = instructions_[GetInstructionIndexForResultId(candidate_id)];
    if (def.opcode != spv::Op::OpPhi)
    {
        return false;
    }

    auto incoming = GetPhiIncoming(def);
    if (incoming.size() < 2)
    {
        return false;
    }

    // We want an incoming value from the continue block.
    // Somewhere in that block the loop counter will have been changed with some arithmetic operation
    uint32_t from_continue_val = 0;

    const BlockInfo& header = cfg_.blocks.at(current_block_id_);
    assertm(header.loop_continue != 0, "DeriveDescriptorSizeID called on a instruction not part of a loop header block");

    uint32_t header_label   = header.label;
    uint32_t continue_label = header.loop_continue;

    for (const auto& inc : incoming) {
        if (inc.parent_label == continue_label) {
            from_continue_val = inc.value_id;
            break;
        }
    }

    if (from_continue_val == 0)
    {
        return false; // no continue edge feeding this phi
    }

    // Look inside the continue block for:
    // from_continue_val = OpIAdd/OpISub(candidate_id, something)
    const BlockInfo& cont_block = cfg_.blocks.at(continue_label);

    for (uint32_t iindex : cont_block.instruction_indices) {
        const Instruction& inst = instructions_[iindex];
        if (inst.opcode != spv::Op::OpIAdd &&
            inst.opcode != spv::Op::OpISub)
        {
            continue;
        }

        if (inst.word_count < 5)
            continue;

        uint32_t result_id = inst.words[2];
        uint32_t op0       = inst.words[3];
        uint32_t op1       = inst.words[4];

        if (result_id != from_continue_val)
            continue;

        // Is candidate_id involved in the add/sub?
        if (op0 == candidate_id || op1 == candidate_id)
        {
            return true;
        }
    }

    return false;
}

uint32_t SPIRVSimulator::DeriveDescriptorSizeID(const Instruction& branch_inst) const
{
    /*
    This function is used to find the result_id variable reference that holds the size of the descriptor.
    it should only be called on a OpBranchConditional instruction that is the terminator of a loop header block

    Returns 0 if:
     - not a loop header branch
     - not an int compare
     - or pattern doesn't match a "counter vs loop block constant" comparison

    Otherwise, it will return the result_id of the descriptor size variable.

    TODO: We should verify that the branch_instruction is part of the current control block (it should never be called in such a context, but it will fail in spectacular ways if someone tries to do so)
    */
    assertmc(branch_inst.opcode == spv::Op::OpBranchConditional, "DeriveDescriptorSizeID called on non-OpBranchConditional instruction");

    uint32_t cond_id = branch_inst.words[1];
    const Instruction& cond_inst = instructions_[GetInstructionIndexForResultId(cond_id)];

    // If this is not a integer comparison, assume the loop is not used for descriptor writeout
    if (!IsRelationalIntCompare(cond_inst.opcode))
    {
        return 0;
    }

    // Handles general cases not covered by the previous check
    if (cond_inst.word_count < 5)
    {
        return 0;
    }

    // Relational compare layout:
    // words[3] = lhs, words[4] = rhs
    uint32_t lhs = cond_inst.words[3];
    uint32_t rhs = cond_inst.words[4];

    // Check which side is a loop-counter phi
    bool lhs_is_counter = IsLoopCounterPhi(lhs);
    bool rhs_is_counter = IsLoopCounterPhi(rhs);

    // The one that is not the counter should be the size
    if (lhs_is_counter && !rhs_is_counter) {
        // while (i < limit)   → bound is rhs
        return rhs;
    }
    if (rhs_is_counter && !lhs_is_counter) {
        // while (limit > i)   → bound is lhs
        return lhs;
    }

    // ambiguous, both or neither look like loop counters
    // in this case, assume its not a descriptor writeout
    return 0;
}

LoopInfo BuildLoopRegion(const CFG& cfg, uint32_t header)
{
    const auto& H = cfg.blocks.at(header);
    LoopInfo L{header, H.loop_merge, H.loop_continue, {}, {}};
    L.blocks.reserve(cfg.blocks.size());

    std::queue<uint32_t> q;
    UnorderedSet<uint32_t> seen;
    seen.reserve(cfg.blocks.size());
    q.push(header);
    seen.insert(header);

    while (!q.empty()) {
        uint32_t b = q.front(); q.pop();
        L.blocks.push_back(b);
        for (uint32_t s : cfg.blocks.at(b).succs) {
            if (s == L.merge) continue;                // don’t cross merge
            if (seen.insert(s).second) q.push(s);
        }
    }
    L.block_set.insert(L.blocks.begin(), L.blocks.end());
    return L;
}


SPIRVSimulator::SPIRVSimulator(const std::vector<uint32_t>& program_words,
                            MemoryFlagTracker*           memory_flag_tracker,
                            SimulationData*              simulation_data,
                            SimulationResults*           simulator_results,
                            InternalPersistentData*      persistent_data,
                            bool                         verbose,
                            uint64_t                     flags) :
    program_words_(std::move(program_words)), verbose_(verbose), flags_(flags)
{
    assertm(simulation_data, "InputData pointer is null");
    assertm(simulator_results, "SimulationResults pointer is null");

    simulation_data_ = simulation_data;
    simulation_results_ = simulator_results;
    persistent_data_ = persistent_data;
    memory_flag_tracker_ = memory_flag_tracker;
    speculation_context_ = std::make_shared<SpeculationContext>();

    shader_address = bit_cast<void*>(program_words.data());

    if (!persistent_data_)
    {
        if (verbose_)
        {
            std::cout << "SPIR-V simulator: Warning, persistent data input not set, the run will be usable only in isolation (single shader content)" << std::endl;
        }
    }

    if ((simulation_data_->shader_id != UINT64_MAX) && persistent_data_ && persistent_data_->IsUninteresting(simulation_data_->shader_id))
    {
        done_ = true;
        return;
    }

    InitializeIdOpsTable();
    BuildCFGFromWords();
    BuildAllLoops();

    stream_ = program_words_;

    void_type_.kind   = Type::Kind::Void;
    void_type_.scalar = { 0, false };

    DecodeHeader();

    ParseAll();
    Validate();

    assertmc(unsupported_opcodes.size() == 0, "Unhandled opcodes detected, implement them to run!");
}

void SPIRVSimulator::BuildCFGFromWords()
{
    cfg_.blocks.reserve(ids_per_instruction_.size());
    cfg_.preds.reserve(ids_per_instruction_.size());
    cfg_.block_order.reserve(ids_per_instruction_.size());

    uint32_t instruction_index = 0;
    for (size_t i = 5; i < program_words_.size(); ) {
        uint32_t first    = program_words_[i];
        const uint16_t wc = first >> kWordCountShift;
        const uint16_t op = (spv::Op)(first & kOpcodeMask);

        auto succ = [&](uint32_t tgt){
            if (!current_block_id_ || !tgt) return;
            auto& bi = cfg_.blocks[current_block_id_];
            bi.succs.push_back(tgt);
            cfg_.preds[tgt].push_back(current_block_id_);
        };

        switch (op) {
            case spv::Op::OpLabel: {
                // Block starts: words[i+1] = result-id == block id
                current_block_id_ = program_words_[i + 1];
                auto& bi = cfg_.blocks[current_block_id_];
                if (bi.label == 0)
                {
                    bi.label = current_block_id_;
                    cfg_.block_order.push_back(current_block_id_);
                }
                break;
            }

            case spv::Op::OpLoopMerge: {
                // operands: merge block id (words[i+1]), continue target id (words[i+2])
                auto& bi = cfg_.blocks[current_block_id_];
                bi.loop_merge    = program_words_[i + 1];
                bi.loop_continue = program_words_[i + 2];
                break;
            }

            case spv::Op::OpSelectionMerge: {
                // operands: merge block id (words[i+1]), selection control
                auto& bi = cfg_.blocks[current_block_id_];
                bi.selection_merge = program_words_[i + 1];
                break;
            }

            // ---- Terminators: add edges ----
            case spv::Op::OpBranch: {
                // words[i+1] = target label
                succ(program_words_[i + 1]);
                break;
            }
            case spv::Op::OpBranchConditional: {
                // Layout: condition-id, true-label, false-label [, weights...]
                succ(program_words_[i + 2]);
                succ(program_words_[i + 3]);
                break;
            }
            case spv::Op::OpSwitch: {
                // Layout: selector-id, default-label, (literal, label)*
                const uint32_t default_label = program_words_[i + 2];
                succ(default_label);
                // Each pair adds another target label
                for (uint32_t k = i + 3; k < i + wc; k += 2)
                {
                    const uint32_t target = program_words_[k + 1];
                    succ(target);
                }
                break;
            }
            // No successors:
            case spv::Op::OpReturn:
            case spv::Op::OpReturnValue:
            case spv::Op::OpUnreachable:
            case spv::Op::OpKill:
            case spv::Op::OpTerminateInvocation:
            case spv::Op::OpEmitMeshTasksEXT:
                break;

            default: break;
        }

        cfg_.blocks[current_block_id_].instruction_indices.push_back(instruction_index);

        i += wc;
        instruction_index += 1;
    }
}

void SPIRVSimulator::DecodeHeader()
{
    assertm(program_words_.size() >= 5,
            "SPIR-V binary is less than 5 words long, it must at least contain a full valid header.");

    uint32_t magic_number = program_words_[0];
    assertm(magic_number == 0x07230203, "Magic SPIR-V header number is invalid, should be: 0x07230203");

    spirv_version_ = program_words_[1];

    if (verbose_)
    {
        uint32_t version_major = (spirv_version_ >> 16) & 0xFFu;
        uint32_t version_minor = (spirv_version_ >> 8) & 0xFFu;
        uint32_t generator     = program_words_[2];
        uint32_t bound         = program_words_[3];
        uint32_t schema        = program_words_[4];

        std::cout << "SPIR-V simulator: Shader header parsed as:" << std::endl;
        std::cout << execIndent << "Version: " << version_major << "." << version_minor << std::endl;
        std::cout << execIndent << "Generator: " << generator << std::endl;
        std::cout << execIndent << "Bound: " << bound << std::endl;
        std::cout << execIndent << "Schema: " << schema << std::endl << std::endl;
    }

    stream_ = std::span<const uint32_t>(program_words_).subspan(5);
}

void SPIRVSimulator::Validate() const
{
    /*
    Do some early sanity checking and validation.
    */
    // TODO: Expand this (a lot)
    for (const auto& [id, t] : types_)
    {
        assertm(!(t.kind == Type::Kind::Array && !types_.contains(t.array.elem_type_id)), "Missing  array elem type");
        assertm(!(t.kind == Type::Kind::Vector && !types_.contains(t.vector.elem_type_id)), "Missing vector elem type");
        assertm(!(t.kind == Type::Kind::RuntimeArray && !types_.contains(t.array.elem_type_id)), "Missing runtie array elem type");
        assertm(!(t.kind == Type::Kind::Matrix && !types_.contains(t.matrix.col_type_id)), "Missing matrix col type");
        assertm(!(t.kind == Type::Kind::Pointer && !types_.contains(t.pointer.pointee_type_id)), "Missing pointee type");

        if (t.kind == Type::Kind::BoolT || t.kind == Type::Kind::Int || t.kind == Type::Kind::Float)
        {
            // if (t.scalar.width == 8 || t.scalar.width == 16) - this case is untested, investigate in case of errors
            assertm(t.scalar.width % 8 == 0, "Scalar bit width is not a multiple of eight, we dont support this at present");
            assertm(t.scalar.width == 8 || t.scalar.width == 16 || t.scalar.width == 32 || t.scalar.width == 64, "We only allow 8, 16, 32 and 64 bit scalars at present");
        }
    }

    assertm(sizeof(void*) == 8, "Systems with non 64 bit pointers are not supported");
}

void SPIRVSimulator::ParseAll()
{
    const size_t instruction_count = ids_per_instruction_.size();
    instructions_.reserve(instruction_count);
    block_label_per_instruction_.reserve(instruction_count);
    result_id_to_inst_index_.assign(program_words_[3], kInvalidInstructionIndex);

    size_t instruction_index = 0;

    if (verbose_)
    {
        std::cout << "SPIR-V simulator: Parsing instructions:" << std::endl;
    }

    bool              in_function = false;
    std::set<spv::Op> unimplemented_opcodes;

    while (!stream_.empty())
    {
        Instruction instruction;
        DecodeInstruction(stream_, instruction);
        instructions_.push_back(instruction);

        bool is_implemented = ExecuteInstruction(instruction, true);
        if (!is_implemented)
        {
            unimplemented_opcodes.insert(instruction.opcode);
        }

        if ((spv::Op)instruction.opcode == spv::Op::OpExtInst)
        {
            uint32_t set_id              = instruction.words[3];
            uint32_t instruction_literal = instruction.words[4];

            if (verbose_)
            {
                std::cout << execIndent << "Found OpExtInst instruction with set ID: " << set_id
                          << ", instruction literal: " << instruction_literal << std::endl;
            }
        }

        if ((spv::Op)instruction.opcode == spv::Op::OpLabel)
        {
            current_block_id_ = instruction.words[1];
        }

        if (((spv::Op)instruction.opcode == spv::Op::OpExecutionMode ||
             (spv::Op)instruction.opcode == spv::Op::OpExecutionModeId) &&
            instruction.word_count >= 3)
        {
            const spv::ExecutionMode mode = static_cast<spv::ExecutionMode>(instruction.words[2]);
            if (mode == spv::ExecutionMode::ExecutionModeLocalSize ||
                mode == spv::ExecutionMode::ExecutionModeLocalSizeId)
            {
                const uint32_t entry_point_id = instruction.words[1];
                entry_point_local_size_mode_instruction_indices_[entry_point_id].push_back(instruction_index);
            }
        }

        block_label_per_instruction_.push_back(current_block_id_);

        bool has_result = false;
        bool has_type   = false;
        spv::HasResultAndType(instruction.opcode, &has_result, &has_type);

        if (has_result)
        {
            if (has_type)
            {
                SetInstructionIndexForResultId(instruction.words[2], instruction_index);
            }
            else
            {
                SetInstructionIndexForResultId(instruction.words[1], instruction_index);
            }
        }

        instruction_index += 1;
    }

    current_block_id_ = 0;

    if (!unimplemented_opcodes.empty())
    {
        std::cout << "SPIR-V simulator: Unimplemented OpCodes detected:" << std::endl;
        for (auto it = unimplemented_opcodes.begin(); it != unimplemented_opcodes.end(); ++it)
        {
            std::cout << execIndent << spv::OpToString(*it) << std::endl;
            unsupported_opcodes.insert(spv::OpToString(*it));
        }
    }

    // Preinitialize to max result ID
    values_.resize(num_result_ids_, std::monostate{});
    value_meta_.resize(num_result_ids_, {0});

    instruction_index = 0;
    for (const auto& instruction : instructions_)
    {
        if (verbose_)
        {
            PrintInstruction(instruction);
        }

        switch (instruction.opcode)
        {
            case spv::Op::OpFunction:
            {
                in_function                  = true;
                funcs_[instruction.words[2]] = { instruction_index, instruction_index + 1, {}, {} };
                prev_defined_func_id_        = instruction.words[2];
                break;
            }
            case spv::Op::OpFunctionEnd:
                in_function = false;
                break;
            case spv::Op::OpFunctionParameter:
            {
                funcs_[prev_defined_func_id_].parameter_ids_.push_back(instruction.words[2]);
                funcs_[prev_defined_func_id_].parameter_type_ids_.push_back(instruction.words[1]);
                break;
            }
            case spv::Op::OpEntryPoint:
            {
                uint32_t entry_point_id       = instruction.words[2];
                entry_points_[entry_point_id] = read_instruction_literal(instruction, 3);
                entry_point_models_[entry_point_id] =
                    static_cast<spv::ExecutionModel>(instruction.words[1]);
                break;
            }
            default:
            {
                if (!in_function)
                {
                    ExecuteInstruction(instruction);
                }
                break;
            }
        }

        ++instruction_index;
    }
}

bool SPIRVSimulator::Run()
{
    if (done_)
    {
        return false;
    }

    if (funcs_.empty())
    {
        std::cerr << "SPIR-V simulator: No functions defined in the shader, cannot start execution" << std::endl;
        return false;
    }

    uint32_t entry_point_function_id = 0;

    if (simulation_data_->entry_point_op_name != "")
    {
        for (const auto& it : entry_points_)
        {
            if (it.second == simulation_data_->entry_point_op_name)
            {
                if (verbose_)
                    std::cout << "SPIR-V simulator: Using entry point with OpName label: " << it.second << std::endl;
                entry_point_function_id = it.first;
                break;
            }
        }

        assertm(entry_point_function_id != 0, "Failed to find an entry point with the given OpName label");
    }

    if (entry_point_function_id == 0)
    {
        if (entry_points_.find(simulation_data_->entry_point_id) == entry_points_.end())
        {
            if (verbose_)
                std::cout << "SPIR-V simulator: Warning, entry point function with index: " << simulation_data_->entry_point_id
                          << " not found, using first available" << std::endl;

            entry_point_function_id = entry_points_.begin()->first;
        }
        else
        {
            if (verbose_)
                std::cout << "SPIR-V simulator: Using entry point with ID: " << simulation_data_->entry_point_id << std::endl;
            entry_point_function_id = simulation_data_->entry_point_id;
        }
    }

    auto stage_it = entry_point_models_.find(entry_point_function_id);
    if (verbose_)
    {
        std::cout << "SPIR-V simulator: Starting execution at entry point with function ID " << entry_point_function_id;
        if (stage_it != entry_point_models_.end()) std::cout << " and shader stage " << spv::ExecutionModelToString(stage_it->second);
        std::cout << std::endl;
    }

    DeriveActiveComputeLocalSize(entry_point_function_id);

    FunctionInfo& function_info = funcs_[entry_point_function_id];

    // We can set the return value to whatever, ignored if the call stack is empty on return
    call_stack_.push_back({
        function_info.first_inst_index,
        0,
        current_heap_index_,
        0,
        0,
        false,
        {}
    });
    ExecuteInstructions();

    if (speculation_context_)
    {
        simulation_results_->speculative_fork_count = speculation_context_->fork_count;
        simulation_results_->speculative_edges_covered = speculation_context_->covered_edges.size();
        simulation_results_->forced_arbitrary_loop_exit_count =
            speculation_context_->forced_loop_exit_count;
    }

    simulation_results_->had_relevant_side_effect |= has_buffer_writes_;

    if ((!has_buffer_writes_) && (simulation_results_->physical_address_data.size() == 0) && (simulation_data_->shader_id != UINT64_MAX) && persistent_data_)
    {
        persistent_data_->MarkUninteresting(simulation_data_->shader_id);
    }

    return false;
}

void SPIRVSimulator::ExecuteInstructions()
{
    while (!call_stack_.empty())
    {
        auto&              stack_frame = call_stack_.back();
        const Instruction& instruction = instructions_[stack_frame.pc++];

        if (verbose_)
        {
            PrintInstruction(instruction);
        }

        if (!ExecuteInstruction(instruction))
        {
            HandleUnimplementedOpcode(instruction);
        }
    }

    if (verbose_)
    {
        std::cout << "SPIR-V simulator: Execution complete!\n" << std::endl;
    }

    for (size_t pointer_pair_index = pointer_pair_output_begin_;
         pointer_pair_index < pointers_to_physical_address_pointers_.size();
         ++pointer_pair_index)
    {
        const std::pair<PointerV, PointerV>& pointer_pair =
            pointers_to_physical_address_pointers_[pointer_pair_index];
        const PointerV& phys_ppointer = pointer_pair.first;
        const PointerV& phys_pointer  = pointer_pair.second;
        const auto      resolved_src  = ResolvePointerV(phys_ppointer);

        const std::byte* canonical_source_ptr  = resolved_src.first;
        uint64_t         canonical_byte_offset = resolved_src.second;

        // Canonicalize nested PhysicalStorageBuffer locations against the containing
        // physical-address-backed host block so gfxr can consume source_ptr + byte_offset
        // through the same block_infos contract used by other buffer-backed sources.
        if (phys_ppointer.storage_class == spv::StorageClass::StorageClassPhysicalStorageBuffer &&
            resolved_src.first != nullptr)
        {
            const uint64_t resolved_src_address = bit_cast<uint64_t>(resolved_src.first);
            for (const auto& map_entry : simulation_data_->physical_address_buffers)
            {
                const size_t           buffer_size = map_entry.second.first;
                const std::byte* const buffer_data = static_cast<std::byte*>(map_entry.second.second);
                if (buffer_data == nullptr || buffer_size == 0)
                {
                    continue;
                }

                const uint64_t host_pointer_start = bit_cast<uint64_t>(buffer_data);
                const uint64_t host_pointer_end   = host_pointer_start + buffer_size;
                if (resolved_src_address >= host_pointer_start && resolved_src_address < host_pointer_end)
                {
                    canonical_source_ptr  = buffer_data;
                    canonical_byte_offset = (resolved_src_address - host_pointer_start) + resolved_src.second;
                    break;
                }
            }
        }

        DataSourceBits source_data;
        source_data.location       = BitLocation::StorageClass;
        source_data.storage_class  = (spv::StorageClass)phys_ppointer.storage_class;
        source_data.source_ptr     = bit_cast<const void*>(canonical_source_ptr);
        source_data.idx            = 0;
        source_data.bit_offset     = 0;
        source_data.bitcount       = 64;
        source_data.val_bit_offset = 0;

        if (phys_ppointer.storage_class == spv::StorageClass::StorageClassFunction)
        {
            // We dont care about these, pointers that are temporary wont exist outside the shader execution context
            // and there will be other references to the actual buffer inputs
            continue;
        }

        if (phys_ppointer.storage_class == spv::StorageClass::StorageClassPushConstant)
        {
            source_data.binding_id = 0;
            source_data.set_id     = 0;
        }
        else if (phys_ppointer.storage_class == spv::StorageClass::StorageClassShaderRecordBufferKHR)
        {
            source_data.binding_id = 0;
            source_data.set_id     = 0;
        }
        else if (phys_ppointer.storage_class != spv::StorageClass::StorageClassPhysicalStorageBuffer)
        {
            assertm(HasDecorator(phys_ppointer.base_result_id, spv::Decoration::DecorationDescriptorSet), "Missing DecorationDescriptorSet for pointee object");
            assertm(HasDecorator(phys_ppointer.base_result_id, spv::Decoration::DecorationBinding), "Missing DecorationBinding for pointee object");

            source_data.binding_id =
                GetDecoratorLiteral(phys_ppointer.base_result_id, spv::Decoration::DecorationBinding);
            source_data.set_id =
                GetDecoratorLiteral(phys_ppointer.base_result_id, spv::Decoration::DecorationDescriptorSet);
        }
        else
        {
            source_data.binding_id = 0;
            source_data.set_id     = 0;
        }

        source_data.byte_offset = canonical_byte_offset;

        PhysicalAddressData output_result;
        output_result.raw_pointer_value = RemapHostToPhysicalPointer(phys_pointer.pointer_handle);
        output_result.bit_components.push_back(source_data);
        simulation_results_->physical_address_data.push_back(output_result);
    }

    pointer_pair_output_begin_ = pointers_to_physical_address_pointers_.size();
}

bool SPIRVSimulator::ExecuteInstruction(const Instruction& instruction, bool dummy_exec)
{
#define R(OPF)                \
    {                         \
        if (!dummy_exec)      \
        {                     \
            OPF(instruction); \
        }                     \
        return true;          \
    }

    switch (instruction.opcode)
    {
        case spv::Op::OpTypeVoid:
            R(T_Void)
        case spv::Op::OpTypeBool:
            R(T_Bool)
        case spv::Op::OpTypeInt:
            R(T_Int)
        case spv::Op::OpTypeFloat:
            R(T_Float)
        case spv::Op::OpTypeVector:
            R(T_Vector)
        case spv::Op::OpTypeMatrix:
            R(T_Matrix)
        case spv::Op::OpTypeArray:
            R(T_Array)
        case spv::Op::OpTypeStruct:
            R(T_Struct)
        case spv::Op::OpTypePointer:
            R(T_Pointer)
        case spv::Op::OpTypeForwardPointer:
            R(T_ForwardPointer)
        case spv::Op::OpTypeRuntimeArray:
            R(T_RuntimeArray)
        case spv::Op::OpTypeFunction:
            R(T_Function)
        case spv::Op::OpTypeImage:
            R(T_Image)
        case spv::Op::OpTypeSampler:
            R(T_Sampler)
        case spv::Op::OpTypeSampledImage:
            R(T_SampledImage)
        case spv::Op::OpTypeOpaque:
            R(T_Opaque)
        case spv::Op::OpTypeNamedBarrier:
            R(T_NamedBarrier)
        case spv::Op::OpTypeAccelerationStructureKHR:
            R(T_AccelerationStructureKHR)
        case spv::Op::OpTypeRayQueryKHR:
            R(T_RayQueryKHR)
        case spv::Op::OpTypeCooperativeMatrixKHR:
            R(T_CooperativeMatrixKHR);
        case spv::Op::OpTypeTensorARM:
            R(T_TensorARM);
        case spv::Op::OpTypeGraphARM:
            R(T_GraphARM);
        case spv::Op::OpEntryPoint:
            R(Op_EntryPoint)
        case spv::Op::OpExtInstImport:
            R(Op_ExtInstImport)
        case spv::Op::OpString:
            R(Op_String)
        case spv::Op::OpConstant:
            R(Op_Constant)
        case spv::Op::OpConstantComposite:
            R(Op_ConstantComposite)
        case spv::Op::OpCompositeConstruct:
            R(Op_CompositeConstruct)
        case spv::Op::OpVariable:
            R(Op_Variable)
        case spv::Op::OpImageTexelPointer:
            R(Op_ImageTexelPointer)
        case spv::Op::OpLoad:
            R(Op_Load)
        case spv::Op::OpCopyObject:
            R(Op_CopyObject)
        case spv::Op::OpCopyLogical:
            R(Op_CopyLogical)
        case spv::Op::OpStore:
            R(Op_Store)
        case spv::Op::OpAccessChain:
            R(Op_AccessChain)
        case spv::Op::OpInBoundsAccessChain:
            R(Op_AccessChain)
        case spv::Op::OpFunction:
            R(Op_Function)
        case spv::Op::OpFunctionEnd:
            R(Op_FunctionEnd)
        case spv::Op::OpFunctionCall:
            R(Op_FunctionCall)
        case spv::Op::OpLabel:
            R(Op_Label)
        case spv::Op::OpBranch:
            R(Op_Branch)
        case spv::Op::OpBranchConditional:
            R(Op_BranchConditional)
        case spv::Op::OpReturn:
            R(Op_Return)
        case spv::Op::OpReturnValue:
            R(Op_ReturnValue)
        case spv::Op::OpINotEqual:
            R(Op_INotEqual)
        case spv::Op::OpFAdd:
            R(Op_FAdd)
        case spv::Op::OpExtInst:
            R(Op_ExtInst)
        case spv::Op::OpSelectionMerge:
            R(Op_SelectionMerge)
        case spv::Op::OpFMul:
            R(Op_FMul)
        case spv::Op::OpLoopMerge:
            R(Op_LoopMerge)
        case spv::Op::OpIAdd:
            R(Op_IAdd)
        case spv::Op::OpISub:
            R(Op_ISub)
        case spv::Op::OpLogicalNot:
            R(Op_LogicalNot)
        case spv::Op::OpCapability:
            R(Op_Capability)
        case spv::Op::OpExtension:
            R(Op_Extension)
        case spv::Op::OpMemoryModel:
            R(Op_MemoryModel)
        case spv::Op::OpMemoryBarrier:
            R(Op_MemoryBarrier)
        case spv::Op::OpExecutionMode:
            R(Op_ExecutionMode)
        case spv::Op::OpExecutionModeId:
            R(Op_ExecutionModeId)
        case spv::Op::OpSource:
            R(Op_Source)
        case spv::Op::OpSourceExtension:
            R(Op_SourceExtension)
        case spv::Op::OpName:
            R(Op_Name)
        case spv::Op::OpMemberName:
            R(Op_MemberName)
        case spv::Op::OpLine:
            R(Op_Line)
        case spv::Op::OpDecorate:
            R(Op_Decorate)
        case spv::Op::OpMemberDecorate:
            R(Op_MemberDecorate)
        case spv::Op::OpArrayLength:
            R(Op_ArrayLength)
        case spv::Op::OpSpecConstant:
            R(Op_SpecConstant)
        case spv::Op::OpSpecConstantOp:
            R(Op_SpecConstantOp)
        case spv::Op::OpSpecConstantComposite:
            R(Op_SpecConstantComposite)
        case spv::Op::OpSpecConstantFalse:
            R(Op_SpecConstantFalse)
        case spv::Op::OpSpecConstantTrue:
            R(Op_SpecConstantTrue)
        case spv::Op::OpUGreaterThanEqual:
            R(Op_UGreaterThanEqual)
        case spv::Op::OpPhi:
            R(Op_Phi)
        case spv::Op::OpConvertUToF:
            R(Op_ConvertUToF)
        case spv::Op::OpConvertSToF:
            R(Op_ConvertSToF)
        case spv::Op::OpFDiv:
            R(Op_FDiv)
        case spv::Op::OpDPdx:
            R(Op_DPdx)
        case spv::Op::OpDPdy:
            R(Op_DPdy)
        case spv::Op::OpDPdxFine:
            R(Op_DPdxFine)
        case spv::Op::OpDPdyFine:
            R(Op_DPdyFine)
        case spv::Op::OpDPdxCoarse:
            R(Op_DPdxCoarse)
        case spv::Op::OpDPdyCoarse:
            R(Op_DPdyCoarse)
        case spv::Op::OpFwidth:
            R(Op_Fwidth)
        case spv::Op::OpFSub:
            R(Op_FSub)
        case spv::Op::OpVectorTimesScalar:
            R(Op_VectorTimesScalar)
        case spv::Op::OpSLessThan:
            R(Op_SLessThan)
        case spv::Op::OpDot:
            R(Op_Dot)
        case spv::Op::OpFOrdGreaterThan:
            R(Op_FOrdGreaterThan)
        case spv::Op::OpFOrdGreaterThanEqual:
            R(Op_FOrdGreaterThanEqual)
        case spv::Op::OpFOrdEqual:
            R(Op_FOrdEqual)
        case spv::Op::OpFOrdNotEqual:
            R(Op_FOrdNotEqual)
        case spv::Op::OpFUnordNotEqual:
            R(Op_FUnordNotEqual)
        case spv::Op::OpCompositeExtract:
            R(Op_CompositeExtract)
        case spv::Op::OpBitcast:
            R(Op_Bitcast)
        case spv::Op::OpIMul:
            R(Op_IMul)
        case spv::Op::OpConvertUToPtr:
            R(Op_ConvertUToPtr)
        case spv::Op::OpUDiv:
            R(Op_UDiv)
        case spv::Op::OpUMod:
            R(Op_UMod)
        case spv::Op::OpSMod:
            R(Op_SMod)
        case spv::Op::OpSRem:
            R(Op_SRem)
        case spv::Op::OpULessThan:
            R(Op_ULessThan)
        case spv::Op::OpConstantTrue:
            R(Op_ConstantTrue)
        case spv::Op::OpConstantFalse:
            R(Op_ConstantFalse)
        case spv::Op::OpConstantNull:
            R(Op_ConstantNull)
        case spv::Op::OpAtomicIAdd:
            R(Op_AtomicIAdd)
        case spv::Op::OpAtomicISub:
            R(Op_AtomicISub)
        case spv::Op::OpAtomicExchange:
            R(Op_AtomicExchange)
        case spv::Op::OpSelect:
            R(Op_Select)
        case spv::Op::OpIEqual:
            R(Op_IEqual)
        case spv::Op::OpVectorShuffle:
            R(Op_VectorShuffle)
        case spv::Op::OpCompositeInsert:
            R(Op_CompositeInsert)
        case spv::Op::OpTranspose:
            R(Op_Transpose)
        case spv::Op::OpSampledImage:
            R(Op_SampledImage)
        case spv::Op::OpImageSampleImplicitLod:
            R(Op_ImageSampleImplicitLod)
        case spv::Op::OpImageSampleDrefImplicitLod:
            R(Op_ImageSampleDrefImplicitLod)
        case spv::Op::OpImageSampleExplicitLod:
            R(Op_ImageSampleExplicitLod)
        case spv::Op::OpImageSampleDrefExplicitLod:
            R(Op_ImageSampleDrefExplicitLod)
        case spv::Op::OpImageFetch:
            R(Op_ImageFetch)
        case spv::Op::OpImageGather:
            R(Op_ImageGather)
        case spv::Op::OpImageRead:
            R(Op_ImageRead)
        case spv::Op::OpImageWrite:
            R(Op_ImageWrite)
        case spv::Op::OpImageQuerySize:
            R(Op_ImageQuerySize)
        case spv::Op::OpImageQuerySizeLod:
            R(Op_ImageQuerySizeLod)
        case spv::Op::OpImageQueryLevels:
            R(Op_ImageQueryLevels)
        case spv::Op::OpFNegate:
            R(Op_FNegate)
        case spv::Op::OpMatrixTimesScalar:
            R(Op_MatrixTimesScalar)
        case spv::Op::OpMatrixTimesVector:
            R(Op_MatrixTimesVector)
        case spv::Op::OpUGreaterThan:
            R(Op_UGreaterThan)
        case spv::Op::OpFOrdLessThan:
            R(Op_FOrdLessThan)
        case spv::Op::OpFOrdLessThanEqual:
            R(Op_FOrdLessThanEqual)
        case spv::Op::OpShiftRightLogical:
            R(Op_ShiftRightLogical)
        case spv::Op::OpShiftLeftLogical:
            R(Op_ShiftLeftLogical)
        case spv::Op::OpBitwiseOr:
            R(Op_BitwiseOr)
        case spv::Op::OpBitwiseAnd:
            R(Op_BitwiseAnd)
        case spv::Op::OpNot:
            R(Op_Not)
        case spv::Op::OpSwitch:
            R(Op_Switch)
        case spv::Op::OpAll:
            R(Op_All)
        case spv::Op::OpAny:
            R(Op_Any)
        case spv::Op::OpBitCount:
            R(Op_BitCount)
        case spv::Op::OpKill:
            R(Op_Kill)
        case spv::Op::OpTerminateInvocation:
            R(Op_TerminateInvocation)
        case spv::Op::OpUnreachable:
            R(Op_Unreachable)
        case spv::Op::OpUndef:
            R(Op_Undef)
        case spv::Op::OpVectorTimesMatrix:
            R(Op_VectorTimesMatrix)
        case spv::Op::OpULessThanEqual:
            R(Op_ULessThanEqual)
        case spv::Op::OpSLessThanEqual:
            R(Op_SLessThanEqual)
        case spv::Op::OpSGreaterThanEqual:
            R(Op_SGreaterThanEqual)
        case spv::Op::OpSGreaterThan:
            R(Op_SGreaterThan)
        case spv::Op::OpSDiv:
            R(Op_SDiv)
        case spv::Op::OpSNegate:
            R(Op_SNegate)
        case spv::Op::OpLogicalEqual:
            R(Op_LogicalEqual)
        case spv::Op::OpLogicalNotEqual:
            R(Op_LogicalNotEqual)
        case spv::Op::OpLogicalOr:
            R(Op_LogicalOr)
        case spv::Op::OpLogicalAnd:
            R(Op_LogicalAnd)
        case spv::Op::OpMatrixTimesMatrix:
            R(Op_MatrixTimesMatrix)
        case spv::Op::OpIsNan:
            R(Op_IsNan)
        case spv::Op::OpIsInf:
            R(Op_IsInf)
        case spv::Op::OpFunctionParameter:
            R(Op_FunctionParameter)
        case spv::Op::OpEmitVertex:
            R(Op_EmitVertex)
        case spv::Op::OpEndPrimitive:
            R(Op_EndPrimitive)
        case spv::Op::OpEmitMeshTasksEXT:
            R(Op_EmitMeshTasksEXT)
        case spv::Op::OpSetMeshOutputsEXT:
            R(Op_SetMeshOutputsEXT)
        case spv::Op::OpUConvert:
            R(Op_UConvert)
        case spv::Op::OpSConvert:
            R(Op_SConvert)
        case spv::Op::OpFConvert:
            R(Op_FConvert)
        case spv::Op::OpImage:
            R(Op_Image)
        case spv::Op::OpConvertFToS:
            R(Op_ConvertFToS)
        case spv::Op::OpConvertFToU:
            R(Op_ConvertFToU)
        case spv::Op::OpFRem:
            R(Op_FRem)
        case spv::Op::OpFMod:
            R(Op_FMod)
        case spv::Op::OpAtomicAnd:
            R(Op_AtomicAnd)
        case spv::Op::OpAtomicOr:
            R(Op_AtomicOr)
        case spv::Op::OpAtomicXor:
            R(Op_AtomicXor)
        case spv::Op::OpAtomicUMax:
            R(Op_AtomicUMax)
        case spv::Op::OpAtomicSMax:
            R(Op_AtomicSMax)
        case spv::Op::OpAtomicUMin:
            R(Op_AtomicUMin)
        case spv::Op::OpBitReverse:
            R(Op_BitReverse)
        case spv::Op::OpBitwiseXor:
            R(Op_BitwiseXor)
        case spv::Op::OpControlBarrier:
            R(Op_ControlBarrier)
        case spv::Op::OpShiftRightArithmetic:
            R(Op_ShiftRightArithmetic)
        case spv::Op::OpGroupNonUniformAll:
            R(Op_GroupNonUniformAll)
        case spv::Op::OpGroupNonUniformAny:
            R(Op_GroupNonUniformAny)
        case spv::Op::OpGroupNonUniformBallot:
            R(Op_GroupNonUniformBallot)
        case spv::Op::OpGroupNonUniformBallotBitCount:
            R(Op_GroupNonUniformBallotBitCount)
        case spv::Op::OpGroupNonUniformBroadcastFirst:
            R(Op_GroupNonUniformBroadcastFirst)
        case spv::Op::OpGroupNonUniformElect:
            R(Op_GroupNonUniformElect)
        case spv::Op::OpGroupNonUniformFAdd:
            R(Op_GroupNonUniformFAdd)
        case spv::Op::OpGroupNonUniformFMax:
            R(Op_GroupNonUniformFMax)
        case spv::Op::OpGroupNonUniformFMin:
            R(Op_GroupNonUniformFMin)
        case spv::Op::OpGroupNonUniformIAdd:
            R(Op_GroupNonUniformIAdd)
        case spv::Op::OpGroupNonUniformShuffle:
            R(Op_GroupNonUniformShuffle)
        case spv::Op::OpGroupNonUniformShuffleXor:
            R(Op_GroupNonUniformShuffleXor)
        case spv::Op::OpGroupNonUniformUMax:
            R(Op_GroupNonUniformUMax)
        case spv::Op::OpGroupNonUniformUMin:
            R(Op_GroupNonUniformUMin)
        case spv::Op::OpGroupNonUniformBitwiseAnd:
            R(Op_GroupNonUniformBitwiseAnd)
        case spv::Op::OpGroupNonUniformQuadSwap:
            R(Op_GroupNonUniformQuadSwap)
        case spv::Op::OpRayQueryGetIntersectionBarycentricsKHR:
            R(Op_RayQueryGetIntersectionBarycentricsKHR)
        case spv::Op::OpRayQueryGetIntersectionTriangleVertexPositionsKHR:
            R(Op_RayQueryGetIntersectionTriangleVertexPositionsKHR)
        case spv::Op::OpRayQueryGetIntersectionFrontFaceKHR:
            R(Op_RayQueryGetIntersectionFrontFaceKHR)
        case spv::Op::OpRayQueryGetIntersectionGeometryIndexKHR:
            R(Op_RayQueryGetIntersectionGeometryIndexKHR)
        case spv::Op::OpRayQueryGetIntersectionInstanceCustomIndexKHR:
            R(Op_RayQueryGetIntersectionInstanceCustomIndexKHR)
        case spv::Op::OpRayQueryGetIntersectionInstanceIdKHR:
            R(Op_RayQueryGetIntersectionInstanceIdKHR)
        case spv::Op::OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR:
            R(Op_RayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR)
        case spv::Op::OpRayQueryGetIntersectionPrimitiveIndexKHR:
            R(Op_RayQueryGetIntersectionPrimitiveIndexKHR)
        case spv::Op::OpRayQueryGetIntersectionTKHR:
            R(Op_RayQueryGetIntersectionTKHR)
        case spv::Op::OpRayQueryGetIntersectionTypeKHR:
            R(Op_RayQueryGetIntersectionTypeKHR)
        case spv::Op::OpRayQueryGetIntersectionObjectToWorldKHR:
            R(Op_RayQueryGetIntersectionObjectToWorldKHR)
        case spv::Op::OpRayQueryGetIntersectionWorldToObjectKHR:
            R(Op_RayQueryGetIntersectionWorldToObjectKHR)
        case spv::Op::OpRayQueryGetIntersectionObjectRayDirectionKHR:
            R(Op_RayQueryGetIntersectionObjectRayDirectionKHR)
        case spv::Op::OpRayQueryGetIntersectionObjectRayOriginKHR:
            R(Op_RayQueryGetIntersectionObjectRayOriginKHR)
        case spv::Op::OpRayQueryGetWorldRayDirectionKHR:
            R(Op_RayQueryGetWorldRayDirectionKHR)
        case spv::Op::OpRayQueryInitializeKHR:
            R(Op_RayQueryInitializeKHR)
        case spv::Op::OpRayQueryProceedKHR:
            R(Op_RayQueryProceedKHR)
	case spv::Op::OpRayQueryConfirmIntersectionKHR:
	    R(Op_RayQueryConfirmIntersectionKHR)
        case spv::Op::OpTraceRayKHR:
            R(Op_TraceRayKHR)
        case spv::Op::OpExecuteCallableKHR:
            R(Op_ExecuteCallableKHR)
        case spv::Op::OpDecorateString:
            R(Op_DecorateString)
        case spv::Op::OpReportIntersectionKHR:
            R(Op_ReportIntersectionKHR)
        case spv::Op::OpIgnoreIntersectionKHR:
            R(Op_IgnoreIntersectionKHR)
        case spv::Op::OpTerminateRayKHR:
            R(Op_TerminateRayKHR)
        case spv::Op::OpCooperativeMatrixLoadKHR:
            R(Op_CooperativeMatrixLoadKHR)
        case spv::Op::OpCooperativeMatrixStoreKHR:
            R(Op_CooperativeMatrixStoreKHR)
        case spv::Op::OpCooperativeMatrixLengthKHR:
            R(Op_CooperativeMatrixLengthKHR)
        case spv::Op::OpCooperativeMatrixMulAddKHR:
            R(Op_CooperativeMatrixMulAddKHR)
        case spv::Op::OpTensorReadARM:
            R(Op_TensorReadARM);
        case spv::Op::OpTensorWriteARM:
            R(Op_TensorWriteARM);
        case spv::Op::OpTensorQuerySizeARM:
            R(Op_TensorQuerySizeARM);
        case spv::Op::OpGraphConstantARM:
            R(Op_GraphConstantARM);
        case spv::Op::OpGraphEntryPointARM:
            R(Op_GraphEntryPointARM);
        case spv::Op::OpGraphARM:
            R(Op_GraphARM);
        case spv::Op::OpGraphInputARM:
            R(Op_GraphInputARM);
        case spv::Op::OpGraphSetOutputARM:
            R(Op_GraphSetOutputARM);
        case spv::Op::OpGraphEndARM:
            R(Op_GraphEndARM);
        default:
        {
            return false;
        }
    }

#undef R
}

void SPIRVSimulator::CreateExecutionFork(const SPIRVSimulator& source,
                                         size_t                control_instruction_index,
                                         uint32_t              forced_target_label,
                                         uint32_t              fork_exit_block_id,
                                         SimulationResults*    fork_simulation_results)
{
    assert(fork_simulation_results != nullptr);

    // Copy the interpreter state. Immutable module data is still copied here,
    // but the number of copies is bounded by covered CFG edges in each concrete
    // execution context. Iterations of arbitrary-controlled loops are
    // canonicalized to a single coverage context.
    *this = source;
    // SimulationData is read-only during execution. Reusing it avoids copying
    // all binding, runtime-array and physical-address maps for every fork.
    simulation_data_    = source.simulation_data_;
    simulation_results_ = fork_simulation_results;

    // Duplicate Value payloads which use shared_ptr internally. Without this,
    // aggregate writes in a fork would mutate the source execution state.
    for (auto& value : values_)
    {
        value = CopyValue(value);
    }

    for (auto& value : function_heap_)
    {
        value = CopyValue(value);
    }

    for (auto& heap_pair : heaps_)
    {
        for (auto& value : heap_pair.second)
        {
            value = CopyValue(value);
        }
    }

    is_execution_fork                    = true;
    current_fork_index_                  = source.current_fork_index_ + 1;
    forced_control_instruction_index_    = control_instruction_index;
    forced_control_target_label_         = forced_target_label;
    fork_exit_block_id_                  = fork_exit_block_id;
    pointer_pair_output_begin_           = source.pointers_to_physical_address_pointers_.size();

    assert(!call_stack_.empty());
    call_stack_.back().pc = control_instruction_index;

    ExecuteInstructions();
    if (simulation_results_)
    {
        simulation_results_->had_relevant_side_effect = simulation_results_->had_relevant_side_effect || has_buffer_writes_;
    }
}

void SPIRVSimulator::ExecuteSpeculativeFork(size_t   control_instruction_index,
                                            uint32_t target_label,
                                            uint32_t fork_exit_block_id)
{
    if (!speculation_context_)
    {
        speculation_context_ = std::make_shared<SpeculationContext>();
    }

    speculation_context_->fork_count += 1;

    if (verbose_)
    {
        std::cout << "SPIR-V simulator: Executing coverage fork at level: "
                  << current_fork_index_ << " to block: " << target_label << std::endl;
    }

    SimulationResults fork_simulation_results;
    SPIRVSimulator     fork;
    fork.CreateExecutionFork(*this,
                             control_instruction_index,
                             target_label,
                             fork_exit_block_id,
                             &fork_simulation_results);

    unsupported_opcodes.insert(fork.unsupported_opcodes.begin(),
                               fork.unsupported_opcodes.end());
    unsupported_opextinsts.insert(fork.unsupported_opextinsts.begin(),
                                  fork.unsupported_opextinsts.end());

    // External memory and the MemoryFlagTracker are deliberately shared with
    // forks. If the fork performed a store, invalidate load-dependent traces
    // in the parent before it resumes on the representative path.
    if (fork.memory_trace_epoch_ != memory_trace_epoch_)
    {
        InvalidateDataSourceTraceCache();
    }

    has_buffer_writes_ |= fork.has_buffer_writes_;
    MergeSimulationResults(fork_simulation_results);

    if (verbose_ && !fork_simulation_results.physical_address_data.empty())
    {
        std::cout << "SPIR-V simulator: Coverage fork complete, got: "
                  << fork_simulation_results.physical_address_data.size()
                  << " physical-address results at execution level: "
                  << current_fork_index_ << std::endl;
    }
}

static bool IsSamePhysicalAddressResult(const PhysicalAddressData& lhs, const PhysicalAddressData& rhs)
{
    const bool lhs_has_range = lhs.physical_address_range.has_value();
    const bool rhs_has_range = rhs.physical_address_range.has_value();
    if (lhs_has_range != rhs_has_range)
    {
        return false;
    }
    if (!lhs_has_range)
    {
        return lhs.raw_pointer_value == rhs.raw_pointer_value && lhs.bit_components == rhs.bit_components;
    }
    if (!lhs.HasValidPhysicalAddressRange() || !rhs.HasValidPhysicalAddressRange())
    {
        return false;
    }
    return lhs.physical_address_range->elementwise_source == rhs.physical_address_range->elementwise_source;
}

void SPIRVSimulator::MergeSimulationResults(const SimulationResults& fork_results)
{
    assert(simulation_results_ != nullptr);

    for (const PhysicalAddressData& candidate : fork_results.physical_address_data)
    {
        const auto duplicate = std::find_if(
            simulation_results_->physical_address_data.begin(),
            simulation_results_->physical_address_data.end(),
            [&candidate](const PhysicalAddressData& existing) {
                return IsSamePhysicalAddressResult(existing, candidate);
            });

        if (duplicate == simulation_results_->physical_address_data.end())
        {
            simulation_results_->physical_address_data.push_back(candidate);
        }
    }

    for (const auto& [buffer, fork_candidates] : fork_results.output_candidates)
    {
        auto& output_candidates = simulation_results_->output_candidates[buffer];
        for (const PhysicalAddressCandidate& candidate : fork_candidates)
        {
            auto existing = std::find_if(
                output_candidates.begin(),
                output_candidates.end(),
                [&candidate](const PhysicalAddressCandidate& item) {
                    return item.address == candidate.address &&
                           item.offset == candidate.offset &&
                           item.payload == candidate.payload;
                });

            if (existing == output_candidates.end())
            {
                output_candidates.push_back(candidate);
            }
            else
            {
                existing->verified |= candidate.verified;
            }
        }
    }

    simulation_results_->full_dispatch_needed |= fork_results.full_dispatch_needed;
    simulation_results_->read_side_pointer_coverage_incomplete |=
        fork_results.read_side_pointer_coverage_incomplete;
    simulation_results_->aborted_long_loop |= fork_results.aborted_long_loop;
    simulation_results_->had_arbitrary_write |= fork_results.had_arbitrary_write;
    simulation_results_->had_relevant_side_effect |=
        fork_results.had_relevant_side_effect;
}

bool SPIRVSimulator::ConsumeForcedControlTarget(size_t control_instruction_index,
                                                uint32_t& target_label)
{
    if (forced_control_instruction_index_ != control_instruction_index)
    {
        return false;
    }

    target_label = forced_control_target_label_;
    forced_control_instruction_index_ = kInvalidInstructionIndex;
    forced_control_target_label_      = 0;
    return true;
}

bool SPIRVSimulator::IsUnderCollapsedControlFlow() const
{
    if (!call_stack_.empty() && call_stack_.back().inherits_collapsed_control_flow)
    {
        return true;
    }

    if (!speculation_context_)
    {
        return false;
    }

    return std::any_of(
        loop_stack_.begin(),
        loop_stack_.end(),
        [this](const ActiveLoop& loop) {
            return speculation_context_->collapsed_loop_activations.contains(
                loop.activation_id);
        });
}

uint32_t SPIRVSimulator::GetStructuredMergeBlock(uint32_t block_id) const
{
    auto block_it = cfg_.blocks.find(block_id);
    if (block_it == cfg_.blocks.end())
    {
        return 0;
    }

    if (block_it->second.loop_merge != 0)
    {
        return block_it->second.loop_merge;
    }

    return block_it->second.selection_merge;
}

SPIRVSimulator::SpeculationEdgeKey
SPIRVSimulator::MakeSpeculationEdgeKey(size_t control_instruction_index,
                                       uint32_t target_label) const
{
    SpeculationEdgeKey key;
    key.instruction_index = control_instruction_index;
    key.target_label      = target_label;
    if (!call_stack_.empty())
    {
        key.function_invocation_id = call_stack_.back().speculation_invocation_id;
    }

    key.loop_iterations.reserve(loop_stack_.size());
    for (const ActiveLoop& active_loop : loop_stack_)
    {
        uint64_t iteration = 0;
        auto counter_it = branch_counters_.find(active_loop.activation_id);
        if (counter_it != branch_counters_.end())
        {
            iteration = counter_it->second;
        }

        if (speculation_context_ &&
            speculation_context_->collapsed_loop_activations.contains(active_loop.activation_id))
        {
            iteration = 0;
        }

        key.loop_iterations.emplace_back(active_loop.header,
                                         active_loop.activation_id,
                                         iteration);
    }

    return key;
}

bool SPIRVSimulator::BlockDominatesLoopContinue(const LoopInfo& loop,
                                                uint32_t        block_id) const
{
    if (block_id == loop.header || block_id == loop.cont)
    {
        return true;
    }

    // A loop's main recurrence test is unavoidable on every route from the
    // header to the continue target. An arbitrary early break normally does
    // not have this property, so it stays iteration-sensitive.
    std::queue<uint32_t> pending;
    UnorderedSet<uint32_t> visited;
    pending.push(loop.header);
    visited.insert(loop.header);

    while (!pending.empty())
    {
        const uint32_t current = pending.front();
        pending.pop();

        auto block_it = cfg_.blocks.find(current);
        if (block_it == cfg_.blocks.end())
        {
            continue;
        }

        for (uint32_t successor : block_it->second.succs)
        {
            if (successor == block_id || successor == loop.merge ||
                loop.block_set.count(successor) == 0)
            {
                continue;
            }

            if (successor == loop.cont)
            {
                return false;
            }

            if (visited.insert(successor).second)
            {
                pending.push(successor);
            }
        }
    }

    return true;
}

std::optional<SPIRVSimulator::LoopExitTarget>
SPIRVSimulator::GetInnermostLoopExitTarget(const std::vector<uint32_t>& targets) const
{
    for (auto active_loop = loop_stack_.rbegin(); active_loop != loop_stack_.rend(); ++active_loop)
    {
        auto loop_it = loops_.find(active_loop->header);
        if (loop_it == loops_.end())
        {
            continue;
        }

        const LoopInfo& loop = loop_it->second;
        bool            has_inside_target = false;
        bool            has_merge_target  = false;

        for (uint32_t target : targets)
        {
            const bool target_inside = target != loop.merge && loop.block_set.count(target) != 0;
            if (target_inside)
            {
                has_inside_target = true;
            }
            else if (target == loop.merge)
            {
                has_merge_target = true;
            }
        }

        if (has_inside_target && has_merge_target &&
            BlockDominatesLoopContinue(loop, current_block_id_))
        {
            return LoopExitTarget{
                active_loop->header,
                loop.merge,
                active_loop->activation_id
            };
        }
    }

    return std::nullopt;
}

void SPIRVSimulator::PrintExecutionContext() const
{
    std::cout << "\n\n##### EXECUTION CONTEXT ######\n" << std::endl;
    if (call_stack_.size() > 0)
    {
        std::cout << "Instruction chain: " << std::endl;
        // Print the current instruction
        auto& stack_frame = call_stack_.back();
        const Instruction& instruction = instructions_[stack_frame.pc];

        // Print all instructions that contributed to the current instructions operands
        PrintInstructionOperandChain(stack_frame.pc);
    }

    // Print any unimplemented opcodes
    if (unsupported_opcodes.size())
    {
        std::cout << "\nUnsupported opcodes in execution context: " << std::endl;
        for (auto& uop : unsupported_opcodes)
        {
            std::cout << execIndent << uop << std::endl;
        }
    }

    // Pring any unimplemented OpExtInst operations
    if (unsupported_opextinsts.size())
    {
        std::cout << "\nUnsupported extended instructions in execution context: " << std::endl;
        for (auto& uop : unsupported_opextinsts)
        {
            std::cout << execIndent << uop << std::endl;
        }
    }

    // Print some stats from the execution state
    std::cout << "Number of stack frames: " << call_stack_.size() << std::endl;

    size_t frame_index = 0;
    for (const auto& frame : call_stack_)
    {
        std::cout << "Stack frame index: " << frame_index << std::endl;
        std::cout << "\tProgram counter: " << frame.pc << std::endl;
        std::cout << "\tHeap index:" << frame.func_heap_index << std::endl;
        frame_index += 1;
    }
}

void SPIRVSimulator::on_loop_begin(uint32_t header)
{
    auto active_loop = std::find_if(
        loop_stack_.rbegin(),
        loop_stack_.rend(),
        [header](const ActiveLoop& loop) { return loop.header == header; });
    assert(active_loop != loop_stack_.rend());
    branch_counters_[active_loop->activation_id] = 0;
}

void SPIRVSimulator::on_loop_exit(uint32_t header)
{
    auto active_loop = std::find_if(
        loop_stack_.rbegin(),
        loop_stack_.rend(),
        [header](const ActiveLoop& loop) { return loop.header == header; });
    if (active_loop != loop_stack_.rend())
    {
        branch_counters_.erase(active_loop->activation_id);
    }
}

void SPIRVSimulator::on_loop_iteration(uint32_t header)
{
    auto active_loop = std::find_if(
        loop_stack_.rbegin(),
        loop_stack_.rend(),
        [header](const ActiveLoop& loop) { return loop.header == header; });
    assert(active_loop != loop_stack_.rend());

    uint64_t& iteration = branch_counters_[active_loop->activation_id];
    iteration += 1;
    if (iteration > MAX_LOOP_COUNT)
    {
        // Just jump to the merge block of the current loop
        const LoopInfo& current_loop = loops_[header];
        call_stack_.back().pc = GetInstructionIndexForResultId(current_loop.merge);
        simulation_results_->aborted_long_loop = true;
    }
}

void SPIRVSimulator::OnEnterBlockHandleLoops()
{
    if (!speculation_context_)
    {
        speculation_context_ = std::make_shared<SpeculationContext>();
    }

    auto push_active_loop = [this](const LoopInfo& loop) {
        const uint64_t activation_id = speculation_context_->next_loop_activation_id++;
        loop_stack_.push_back({loop.header, loop.merge, activation_id});
        on_loop_begin(loop.header);
    };

    // Called when we enter a new structured control flow block
    while (!loop_stack_.empty()) {
        const auto& top = loop_stack_.back();
        const auto& L   = loops_.at(top.header);
        const bool inside = L.block_set.count(current_block_id_) != 0;
        if (inside || (current_block_id_ == top.merge)){
            break;
        }
        on_loop_exit(top.header);
        loop_stack_.pop_back();
    }

    // Exited to merge of top loop?
    while (!loop_stack_.empty() && (current_block_id_ == loop_stack_.back().merge))
    {
        auto top = loop_stack_.back();
        on_loop_exit(top.header);
        loop_stack_.pop_back();
    }

    // Is curr a loop header?
    auto it = loops_.find(current_block_id_);
    if (it != loops_.end()) {
        const auto& L = it->second;
        const bool prev_inside = L.block_set.count(prev_block_id_) != 0;

        if (!prev_inside) {
            // First entry from outside → one-off
            push_active_loop(L);
        } else {
            // Back-edge / next iteration
            if (!loop_stack_.empty() && (loop_stack_.back().header == L.header)) {
                on_loop_iteration(L.header);
            } else {
                // (Rare) stack drift; fix it:
                push_active_loop(L);
                on_loop_iteration(L.header);
            }
        }
    }
}

void SPIRVSimulator::HandleUnimplementedOpcode(const Instruction& instruction)
{
    if (verbose_)
    {
        std::cout << execIndent << "Found unimplemented opcode during execution of instruction: " << std::endl;
        PrintInstruction(instruction);
    }
}

std::string SPIRVSimulator::GetValueString(const Value& value) const
{
    if (std::holds_alternative<double>(value))
    {
        return "double";
    }
    if (std::holds_alternative<uint64_t>(value))
    {
        return "uint64_t";
    }
    if (std::holds_alternative<int64_t>(value))
    {
        return "int64_t";
    }
    if (std::holds_alternative<std::monostate>(value))
    {
        return "std::monostate";
    }
    if (std::holds_alternative<std::shared_ptr<VectorV>>(value))
    {
        return "std::shared_ptr<VectorV>";
    }
    if (std::holds_alternative<std::shared_ptr<MatrixV>>(value))
    {
        return "std::shared_ptr<MatrixV>";
    }
    if (std::holds_alternative<std::shared_ptr<AggregateV>>(value))
    {
        return "std::shared_ptr<AggregateV>";
    }
    if (std::holds_alternative<PointerV>(value))
    {
        return "PointerV";
    }
    if (std::holds_alternative<SampledImageV>(value))
    {
        return "SampledImageV";
    }

    return "";
}

std::string SPIRVSimulator::GetTypeString(const Type& type) const
{
    if (type.kind == Type::Kind::Void)
    {
        return "void";
    }
    if (type.kind == Type::Kind::BoolT)
    {
        return "bool";
    }
    if (type.kind == Type::Kind::Int)
    {
        return "int";
    }
    if (type.kind == Type::Kind::Float)
    {
        return "float";
    }
    if (type.kind == Type::Kind::Vector)
    {
        return "vector";
    }
    if (type.kind == Type::Kind::Matrix)
    {
        return "matrix";
    }
    if (type.kind == Type::Kind::Array)
    {
        return "array";
    }
    if (type.kind == Type::Kind::RuntimeArray)
    {
        return "runtime_array";
    }
    if (type.kind == Type::Kind::Struct)
    {
        return "struct";
    }
    if (type.kind == Type::Kind::Pointer)
    {
        return "pointer";
    }

    if (type.kind == Type::Kind::Image)
    {
        return "Image";
    }
    if (type.kind == Type::Kind::Sampler)
    {
        return "Sampler";
    }
    if (type.kind == Type::Kind::SampledImage)
    {
        return "SampledImage";
    }
    if (type.kind == Type::Kind::Opaque)
    {
        return "Opaque";
    }
    if (type.kind == Type::Kind::NamedBarrier)
    {
        return "NamedBarrier";
    }
    if (type.kind == Type::Kind::AccelerationStructureKHR)
    {
        return "AccelerationStructureKHR";
    }
    if (type.kind == Type::Kind::RayQueryKHR)
    {
        return "RayQueryKHR";
    }
    if (type.kind == Type::Kind::CooperativeMatrixKHR)
    {
        return "CooperativeMatrixKHR";
    }
    if (type.kind == Type::Kind::TensorARM)
    {
        return "TensorARM";
    }
    if (type.kind == Type::Kind::GraphARM)
    {
        return "GraphARM";
    }

    return "";
}

void SPIRVSimulator::PrintInstructionOperandChain(size_t pc) const
{
    /*
    Print all instruction that contributed to the input instructions operands
    */
    UnorderedSet<uint32_t> visiting;
    PrintInstructionOperandChainVisiting(pc, visiting);
}


void SPIRVSimulator::PrintInstructionOperandChainVisiting(
        size_t pc,
        UnorderedSet<uint32_t>& visiting) const
{
    const Instruction& instruction = instructions_[pc];

    bool has_result = false;
    bool has_type   = false;
    spv::HasResultAndType(instruction.opcode, &has_result, &has_type);

    uint32_t type_id = 0;
    if (has_type)
    {
        type_id = instruction.words[1];
    }

    uint32_t result_id  = 0;
    if (has_result)
    {
        if (has_type)
        {
            result_id = instruction.words[2];
        }
        else
        {
            result_id = instruction.words[1];
        }

    }
    else
    {
        PrintInstruction(instruction);
        return;
    }

    if (!result_id_to_inst_index_.at(result_id))
    {
        return;
    }

    if (!visiting.insert(result_id).second)
    {
        if (verbose_)
        {
            std::cout << execIndent
                    << "Cycle detected, stopping here: "
                    << result_id << std::endl;
        }
        return;
    }

    const std::vector<uint32_t> id_operands = ids_per_instruction_[result_id_to_inst_index_.at(result_id)];
    for (auto& operand : id_operands)
    {
        PrintInstructionOperandChainVisiting(result_id_to_inst_index_.at(operand), visiting);
    }

    visiting.erase(result_id);
    PrintInstruction(instruction);
}

void SPIRVSimulator::PrintInstruction(const Instruction& instruction) const
{
    bool has_result = false;
    bool has_type   = false;
    spv::HasResultAndType(instruction.opcode, &has_result, &has_type);

    std::stringstream result_and_type;

    uint32_t result_offset = 0;
    if (has_result)
    {
        if (has_type)
        {
            result_offset = 2;
        }
        else
        {
            result_offset = 1;
        }
    }

    if (has_type)
    {
        bool has_type_value = types_.find(instruction.words[1]) != types_.end();
        if (has_type_value)
        {
            result_and_type << GetTypeString(GetTypeByTypeId(instruction.words[1])) << "(" << instruction.words[1]
                            << ") ";
        }
    }

    if (result_offset)
    {
        result_and_type << instruction.words[result_offset] << " ";
    }

    std::cout << std::right << std::setw(22) << result_and_type.str() << spv::OpToString(instruction.opcode) << " ";

    if (instruction.opcode == spv::Op::OpExtInstImport)
    {
        std::cout << std::string((char*)(&instruction.words[2]), (instruction.word_count - 2) * 4);
    }
    else if (instruction.opcode == spv::Op::OpName)
    {
        std::cout << instruction.words[1] << " ";
        std::cout << std::string((char*)(&instruction.words[2]), (instruction.word_count - 2) * 4);
    }
    else if (instruction.opcode == spv::Op::OpMemberName)
    {
        std::cout << instruction.words[1] << " " << instruction.words[2] << " ";
        std::cout << std::string((char*)(&instruction.words[3]), (instruction.word_count - 3) * 4);
    }
    else if (instruction.opcode == spv::Op::OpExtension)
    {
        std::cout << instruction.words[1] << " ";
        std::cout << std::string((char*)(&instruction.words[2]), (instruction.word_count - 2) * 4);
    }
    else if (instruction.opcode == spv::Op::OpEntryPoint)
    {
        std::cout << instruction.words[1] << " " << instruction.words[2] << " ";
        std::cout << std::string((char*)(&instruction.words[3]), (instruction.word_count - 3) * 4);
    }
    else if (instruction.opcode == spv::Op::OpLine)
    {
        uint32_t file_id = instruction.words[1];
        uint32_t line    = instruction.words[2];
        uint32_t column  = instruction.words[3];
        std::cout << file_id << " ";
        if (string_literals_.find(file_id) != string_literals_.end())
        {
            std::cout << "\"" << string_literals_.at(file_id) << "\" ";
        }
        std::cout << line << ":" << column;
    }
    else if (instruction.opcode == spv::Op::OpString)
    {
        std::cout << instruction.words[1] << " ";
        std::cout << read_instruction_literal(instruction, 2);
    }
    else if (instruction.opcode == spv::Op::OpDecorateString)
    {
        std::cout << instruction.words[1] << " " << instruction.words[2] << " " << "<...>";
    }
    else if (instruction.opcode == spv::Op::OpTypePointer)
    {
        std::cout << spv::StorageClassToString((spv::StorageClass)instruction.words[2]) << " "
                  << GetTypeString(GetTypeByTypeId(instruction.words[3])) << "(" << instruction.words[3] << ") ";
    }
    else if (instruction.opcode == spv::Op::OpVariable)
    {
        std::cout << spv::StorageClassToString((spv::StorageClass)instruction.words[3]) << " ";
        for (uint32_t i = 4; i < instruction.word_count; ++i)
        {
            std::cout << instruction.words[i] << " ";
        }
    }
    else
    {
        for (uint32_t i = result_offset; i < instruction.word_count; ++i)
        {
            if (i == result_offset)
            {
                continue;
            }
            if (instruction.opcode == spv::Op::OpDecorate)
            {
                if (i == 2)
                {
                    std::cout << spv::DecorationToString((spv::Decoration)instruction.words[i]) << " ";
                }
                else
                {
                    std::cout << instruction.words[i] << " ";
                }
            }
            else if (instruction.opcode == spv::Op::OpMemberDecorate)
            {
                if (i == 3)
                {
                    std::cout << spv::DecorationToString((spv::Decoration)instruction.words[i]) << " ";
                }
                else
                {
                    std::cout << instruction.words[i] << " ";
                }
            }
            else
            {
                std::cout << instruction.words[i] << " ";
            }
        }
    }

    std::cout << std::endl;
}

bool SPIRVSimulator::HasDecorator(uint32_t result_id, spv::Decoration decorator) const
{
    /*
    Checks if a result_id has been decorated with the given decoration.
    */
    if (auto decorator_it  = decorators_.find(result_id);
             decorator_it != decorators_.end())
    {
        for (const auto& decorator_data : decorator_it->second)
        {
            if (decorator == decorator_data.kind)
            {
                return true;
            }
        }
    }
    return false;
}

bool SPIRVSimulator::HasDecorator(uint32_t result_id, uint32_t member_id, spv::Decoration decorator) const
{
    /*
    Checks if a given member in a result_id has been decorated with the given decoration.
    */
    if (auto struct_deco_it = struct_decorators_.find(result_id);
             struct_deco_it != struct_decorators_.end())
    {
        if (auto decorator_it = struct_deco_it->second.find(member_id);
                 decorator_it != struct_deco_it->second.end())
        {
            for (const auto& decorator_data : decorator_it->second)
            {
                if (decorator == decorator_data.kind)
                {
                    return true;
                }
            }
        }
        else
        {
            return false;
        }
    }
    return false;
}

uint32_t SPIRVSimulator::GetDecoratorLiteral(uint32_t result_id, spv::Decoration decorator, size_t literal_offset) const
{
    /*
    This will abort if the target id does not have the given decorator
    Check with HasDecorator first
    */
    if (auto decorator_it = decorators_.find(result_id);
             decorator_it != decorators_.end())
    {
        for (const auto& decorator_data : decorator_it->second)
        {
            if (decorator_data.kind == decorator)
            {
                if (decorator_data.literals.size() <= literal_offset)
                {
                    assertxc("Literal offset OOB");
                }

                return decorator_data.literals[literal_offset];
            }
        }
    }

    // Should never happen
    assertxc("No matching decorators for result ID");
    return 0;
}

uint32_t SPIRVSimulator::GetDecoratorLiteral(uint32_t        result_id,
                                             uint32_t        member_id,
                                             spv::Decoration decorator,
                                             size_t          literal_offset) const
{
    /*
    This will abort if the target id does not have the given decorator
    Check with HasDecorator first
    */
    if (auto struct_deco_it = struct_decorators_.find(result_id);
             struct_deco_it != struct_decorators_.end())
    {
        if (auto decorator_it = struct_deco_it->second.find(member_id); 
                 decorator_it != struct_deco_it->second.end())
        {
            for (const auto& decorator_data : decorator_it->second) 
            {
                if (decorator_data.kind == decorator)
                {
                    assertmc(decorator_data.literals.size() > literal_offset, "Literal offset OOB");

                    return decorator_data.literals[literal_offset];
                }
            }
        }
    }

    // Should never happen
    assertxc("No matching decorators for result ID");
    return 0;
}

const Type& SPIRVSimulator::GetTypeByResultId(uint32_t result_id) const
{
    /*
    Returns the type struct mapping to a given result_id.
    result_id must be the result ID of a SPIR-V instruction.
    */
    size_t             instruction_index = GetInstructionIndexForResultId(result_id);
    const Instruction& instruction       = instructions_[instruction_index];

    bool has_result = false;
    bool has_type   = false;
    spv::HasResultAndType(instruction.opcode, &has_result, &has_type);

    if (has_type)
    {
        uint32_t inst_type_id = instruction.words[1];
        assertmc(types_.find(inst_type_id) != types_.end(), "No type found for type_id");
        return types_.at(inst_type_id);
    }
    else
    {
        return void_type_;
    }
}

uint32_t SPIRVSimulator::GetIntegerWidthByResultId(uint32_t result_id) const
{
    const Type& type = GetTypeByResultId(result_id);

    assertmc(type.kind == Type::Kind::Int && type.scalar.width >= 8 && type.scalar.width <= 64, "Invalid integer type in Op_AccessChain");

    return type.scalar.width;
}

const Type& SPIRVSimulator::GetTypeByTypeId(uint32_t type_id) const
{
    /*
    Returns the type struct mapping to a given type_id.
    */
    assertmc(types_.find(type_id) != types_.end(), "Type does not exist");
    return types_.at(type_id);
}

// ---------------------------------------------------------------------------
//  Value creation and inspect helpers
// ---------------------------------------------------------------------------

size_t SPIRVSimulator::CountSetBits(const Value& value, uint32_t type_id, bool* is_arbitrary) const
{
    assertmc(types_.find(type_id) != types_.end(), "No valid type for the given ID was found");

    const Type& type = GetTypeByTypeId(type_id);

    assertmc(type.kind != Type::Kind::Void, "Attempt to extract set bits of a void type value");

    *is_arbitrary   = false;
    size_t bitcount = 0;
    if (type.kind == Type::Kind::BoolT)
    {
        bitcount += CountBitsUInt(std::get<uint64_t>(value), type.scalar.width);
    }
    else if (type.kind == Type::Kind::Int)
    {
        if (!type.scalar.is_signed)
        {
            bitcount += CountBitsUInt(std::get<uint64_t>(value), type.scalar.width);
        }
        else
        {
            bitcount += CountBitsUInt(bit_cast<uint64_t>(std::get<int64_t>(value)), type.scalar.width);
        }
    }
    else if (type.kind == Type::Kind::Float)
    {
        bitcount += CountBitsUInt(bit_cast<uint64_t>(std::get<double>(value)), type.scalar.width);
    }
    else if (type.kind == Type::Kind::Vector)
    {
        uint32_t                        elem_type_id = type.vector.elem_type_id;
        const std::shared_ptr<VectorV>& vec          = std::get<std::shared_ptr<VectorV>>(value);

        for (size_t i = 0; i < type.vector.elem_count; ++i)
        {
            bitcount += CountSetBits(vec->elems[i], elem_type_id, is_arbitrary);
        }
    }
    else if (type.kind == Type::Kind::Matrix)
    {
        uint32_t                        col_type_id = type.matrix.col_type_id;
        const std::shared_ptr<MatrixV>& mat         = std::get<std::shared_ptr<MatrixV>>(value);

        for (size_t i = 0; i < type.matrix.col_count; ++i)
        {
            bitcount += CountSetBits(mat->cols[i], col_type_id, is_arbitrary);
        }
    }
    else if (type.kind == Type::Kind::Array)
    {
        uint32_t                           elem_type_id = type.vector.elem_type_id;
        uint64_t                           array_len    = GetArrayLength(type.array.length_id);
        const std::shared_ptr<AggregateV>& agg          = std::get<std::shared_ptr<AggregateV>>(value);

        for (size_t i = 0; i < array_len; ++i)
        {
            bitcount += CountSetBits(agg->elems[i], elem_type_id, is_arbitrary);
        }
    }
    else if (type.kind == Type::Kind::RuntimeArray)
    {
        assertxc("Fetching bitsize of RuntimeArray, this is currently not implemented");

        // uint32_t elem_type_id = type.vector.elem_type_id;
        // uint64_t array_len = std::get<uint64_t>(GetValue(type.array.length_id));
        // bitcount += GetBitsizeOfType(elem_type_id);
    }
    else if (type.kind == Type::Kind::Struct)
    {
        assertmc(struct_members_.find(type_id) != struct_members_.end(), "Struct has no members");
        const std::shared_ptr<AggregateV>& agg = std::get<std::shared_ptr<AggregateV>>(value);

        uint32_t member_index = 0;
        for (uint32_t member_type_id : struct_members_.at(type_id))
        {
            bitcount += CountSetBits(agg->elems[member_index], member_type_id, is_arbitrary);
            member_index += 1;
        }
    }
    else if (type.kind == Type::Kind::Pointer)
    {
        // This makes the result arbitrary
        *is_arbitrary = true;
        bitcount += 8 * 8;
    }

    return bitcount;
}

size_t SPIRVSimulator::GetBitsizeOfType(uint32_t type_id) const
{
    /*
    Returns the full bitsize of the type associated with the given type ID.
    type_id must be the result of a OpType* instruction.
    */
    assertmc(types_.find(type_id) != types_.end(), "No valid type for the given ID was found");

    const Type& type = GetTypeByTypeId(type_id);

    assertmc(type.kind != Type::Kind::Void, "Attempt to extract size of a void type");

    if (verbose_)
    {
        std::cout << execIndent << "Fetching bitsize of type with ID: " << type_id << std::endl;
    }

    size_t bitcount = 0;
    if (type.kind == Type::Kind::BoolT || type.kind == Type::Kind::Int || type.kind == Type::Kind::Float)
    {
        bitcount += type.scalar.width;
    }
    else if (type.kind == Type::Kind::Vector)
    {
        uint32_t elem_type_id = type.vector.elem_type_id;
        bitcount += GetBitsizeOfType(elem_type_id) * type.vector.elem_count;
    }
    else if (type.kind == Type::Kind::Matrix)
    {
        uint32_t col_type_id = type.matrix.col_type_id;
        bitcount += GetBitsizeOfType(col_type_id) * type.matrix.col_count;
    }
    else if (type.kind == Type::Kind::Array)
    {
        uint32_t elem_type_id = type.vector.elem_type_id;
        uint64_t array_len    = GetArrayLength(type.array.length_id);

        bitcount += GetBitsizeOfType(elem_type_id) * array_len;
    }
    else if (type.kind == Type::Kind::RuntimeArray)
    {
        // Assume runtime arrays are pointers in the simulator
        bitcount += 8 * 8;
    }
    else if (type.kind == Type::Kind::Struct)
    {
        assertmc(struct_members_.find(type_id) != struct_members_.end(), "Struct has no members");

        for (uint32_t member_type_id : struct_members_.at(type_id))
        {
            bitcount += GetBitsizeOfType(member_type_id);
        }
    }
    else if (type.kind == Type::Kind::Pointer)
    {
        bitcount += 8 * 8;
    }
    else if (
        type.kind == Type::Kind::Image ||
        type.kind == Type::Kind::Sampler ||
        type.kind == Type::Kind::SampledImage ||
        type.kind == Type::Kind::Opaque ||
        type.kind == Type::Kind::NamedBarrier ||
        type.kind == Type::Kind::AccelerationStructureKHR ||
        type.kind == Type::Kind::RayQueryKHR)
    {
        assertxc("Fetching bitsize of an opaque handle, this is currently not implemented");
    }

    return bitcount;
}

uint32_t SPIRVSimulator::GetTargetPointerType(const PointerV& pointer) const
{
    assertmc(types_.find(pointer.base_type_id) != types_.end(), "No valid type for the given pointer type ID was found");

    const Type* type = &GetTypeByTypeId(pointer.base_type_id);

    uint32_t type_id = type->pointer.pointee_type_id;
    type             = &GetTypeByTypeId(type_id);
    for (uint32_t idx : pointer.idx_path)
    {
        if (type->kind == Type::Kind::Struct)
        {
            assertmc(struct_members_.find(type_id) != struct_members_.end(), "Struct has no members");

            type_id = struct_members_.at(type_id)[idx];
            type    = &GetTypeByTypeId(type_id);
        }
        else if ((type->kind == Type::Kind::Array) || (type->kind == Type::Kind::RuntimeArray))
        {
            type_id = type->array.elem_type_id;
            type    = &GetTypeByTypeId(type_id);
        }
        else if (type->kind == Type::Kind::Vector)
        {
            type_id = type->vector.elem_type_id;
            type    = &GetTypeByTypeId(type_id);
        }
        else if (type->kind == Type::Kind::Matrix)
        {
            type_id = type->matrix.col_type_id;
            type    = &GetTypeByTypeId(type_id);
        }
        else if (type->kind == Type::Kind::Pointer)
        {
            type_id = type->pointer.pointee_type_id;
            type    = &GetTypeByTypeId(type_id);
        }
        else if (type->kind == Type::Kind::CooperativeMatrixKHR)
        {
            type_id = type->coopMatrix.component_type_id;
            type    = &GetTypeByTypeId(type_id);
        }
        else if (type->kind == Type::Kind::TensorARM)
        {
            type_id = type->tensor.element_type_id;
            type    = &GetTypeByTypeId(type_id);
        }
        else
        {
            assertxc("Unhandled type in GetBitsizeOfTargetType");
        }
    }

    return type_id;
}

size_t SPIRVSimulator::GetBitsizeOfTargetType(const PointerV& pointer) const
{
    /*
    Returns the full bitsize of the type pointed to by the given pointer.
    The pointers type_id field must be the result of a OpType* instruction.
    */
    assertmc(types_.find(pointer.base_type_id) != types_.end(), "No valid type for the given pointer type ID was found");

    uint32_t type_id = GetTargetPointerType(pointer);

    return GetBitsizeOfType(type_id);
}

void SPIRVSimulator::GetBaseTypeIDs(uint32_t type_id, std::vector<uint32_t>& output) const
{
    /*
    Gets all the scalar types in a compond types, laid out as they are in memory.
    */
    const Type& type = GetTypeByTypeId(type_id);

    assertmc(type.kind != Type::Kind::Void, "Attempt to extract size of a void type");

    if (type.kind == Type::Kind::BoolT || type.kind == Type::Kind::Int || type.kind == Type::Kind::Float ||
        type.kind == Type::Kind::Pointer)
    {
        output.push_back(type_id);
    }
    else if (type.kind == Type::Kind::Vector)
    {
        uint32_t elem_type_id = type.vector.elem_type_id;
        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            output.push_back(elem_type_id);
        }
    }
    else if (type.kind == Type::Kind::Matrix)
    {
        uint32_t col_type_id = type.matrix.col_type_id;
        for (uint32_t i = 0; i < type.matrix.col_count; ++i)
        {
            GetBaseTypeIDs(col_type_id, output);
        }
    }
    else if (type.kind == Type::Kind::Array || type.kind == Type::Kind::RuntimeArray)
    {
        uint32_t elem_type_id = type.vector.elem_type_id;
        uint64_t array_len    = GetArrayLength(type.array.length_id);
        for (uint64_t i = 0; i < array_len; ++i)
        {
            GetBaseTypeIDs(elem_type_id, output);
        }
    }
    else if (type.kind == Type::Kind::Struct)
    {
        for (uint32_t member_type_id : struct_members_.at(type_id))
        {
            GetBaseTypeIDs(member_type_id, output);
        }
    }
}

bool SPIRVSimulator::IsMemberOfStruct(uint32_t member_id, uint32_t& struct_id, uint32_t& member_literal) const
{
    // whether an array of matrix is a member of struct
    const Type& type = GetTypeByTypeId(member_id);
    if (type.kind == Type::Kind::Matrix)
    {
        for (const auto& it : types_)
        {
            if ((it.second.kind == Type::Kind::Array) && (it.second.array.elem_type_id == member_id))
            {
                member_id = it.first;
                break;
            }
        }
    }

    for (const auto& it : struct_members_)
    {
        uint32_t literal = 0;
        for (const auto& member : it.second)
        {
            // A matrix type can be reused by both memory-layout and logical structures. Only a
            // structure member with matrix layout decorations determines the representation of
            // the matrix in external memory.
            if (member == member_id &&
                HasDecorator(it.first, literal, spv::Decoration::DecorationMatrixStride))
            {
                struct_id      = it.first;
                member_literal = literal;
                return true;
            }
            literal++;
        }
    }
    return false;
}

uint32_t SPIRVSimulator::GetMatrixColumnStride(uint32_t matrix_type_id) const
{
    const Type& matrix_type = GetTypeByTypeId(matrix_type_id);
    assertmc(matrix_type.kind == Type::Kind::Matrix, "Expected a matrix type");

    uint32_t struct_id      = 0;
    uint32_t member_literal = 0;
    if (IsMemberOfStruct(matrix_type_id, struct_id, member_literal))
    {
        return GetDecoratorLiteral(struct_id, member_literal, spv::Decoration::DecorationMatrixStride);
    }

    // MatrixStride is a structure-member layout decoration. Standalone logical matrices use the simulator's
    // tightly packed column representation and therefore advance by one complete column.
    const size_t column_bit_size = GetBitsizeOfType(matrix_type.matrix.col_type_id);
    return static_cast<uint32_t>((column_bit_size + CHAR_BIT - 1) / CHAR_BIT);
}

void SPIRVSimulator::ReadWords(const std::byte* external_pointer, uint32_t type_id, std::vector<uint32_t>& buffer_data) const
{
    /*
    Extracts 32 bit word values with type matching type_id from the external_pointer byte buffer
    */
    const Type& type = GetTypeByTypeId(type_id);

    assertmc(type.kind != Type::Kind::Void, "Attempt to extract a void type from a buffer");

    if (type.kind == Type::Kind::Struct)
    {
        uint32_t member_offset_id = 0;
        for (uint32_t member_type_id : struct_members_.at(type_id))
        {
            // They must have offset decorators
            assertmc(HasDecorator(type_id, member_offset_id, spv::Decoration::DecorationOffset), "No offset decorator for input struct member");

            const std::byte* member_offset_pointer =
                external_pointer + GetDecoratorLiteral(type_id, member_offset_id, spv::Decoration::DecorationOffset);
            ReadWords(member_offset_pointer, member_type_id, buffer_data);
            member_offset_id += 1;
        }
    }
    else if (type.kind == Type::Kind::Array || type.kind == Type::Kind::RuntimeArray)
    {
        // They must have a stride decorator (TODO: unless they contain blocks, but we can deal with that later)
        assertmc(HasDecorator(type_id, spv::Decoration::DecorationArrayStride),
                "No ArrayStride decorator for input array, check if this is a block array and add "
                "support for it if so");

        uint32_t array_stride = GetDecoratorLiteral(type_id, spv::Decoration::DecorationArrayStride);

        if (type.array.length_id == 0)
        {
            // Runtime array, special handling, extract one element
            // TODO: We should probably change this and use sparse loads with maps or something
            ReadWords(external_pointer, type.array.elem_type_id, buffer_data);
        }
        else
        {
            uint64_t array_len = GetArrayLength(type.array.length_id);

            for (uint64_t array_index = 0; array_index < array_len; ++array_index)
            {
                const std::byte* member_offset_pointer = external_pointer + array_stride * array_index;
                ReadWords(member_offset_pointer, type.array.elem_type_id, buffer_data);
            }
        }
    }
    else if (type.kind == Type::Kind::Matrix)
    {
        uint32_t struct_id      = 0;
        uint32_t member_literal = 0;
        uint32_t component_stride = 0;
        bool     row_major        = false;
        bool isMember = IsMemberOfStruct(type_id, struct_id, member_literal);
        if (isMember)
        {
            assertmc(HasDecorator(struct_id, member_literal, spv::Decoration::DecorationMatrixStride),
                    "No MatrixStride decorator for input matrix as a struct member");
            assertmc(HasDecorator(struct_id, member_literal, spv::Decoration::DecorationRowMajor) ||
                        HasDecorator(struct_id, member_literal, spv::Decoration::DecorationColMajor),
                    "No RowMajor or ColMajor decorator for input matrix as a struct member");
            component_stride = GetDecoratorLiteral(struct_id, member_literal, spv::Decoration::DecorationMatrixStride);
            row_major        = HasDecorator(struct_id, member_literal, spv::Decoration::DecorationRowMajor);
        }
        else
        {
            component_stride = GetMatrixColumnStride(type_id);
            row_major        = HasDecorator(type_id, spv::Decoration::DecorationRowMajor);
        }

        const Type& col_type = GetTypeByTypeId(type.matrix.col_type_id);
        assertmc(col_type.kind == Type::Kind::Vector, "Non-vector column type found in matrix");

        // Because row-major matrices may not have a valid col type, we extract the subcomponents directly
        // We basically treat it as an array
        // Always extract to a column major order to simplify stuff later
        uint32_t col_count = type.matrix.col_count;
        uint32_t row_count = col_type.vector.elem_count;

        uint32_t bytes_per_subcomponent = std::ceil((double)(GetBitsizeOfType(col_type.vector.elem_type_id) / 8));

        for (uint64_t col_index = 0; col_index < col_count; ++col_index)
        {
            for (uint64_t row_index = 0; row_index < row_count; ++row_index)
            {
                const std::byte* member_offset_pointer;
                if (row_major)
                {
                    member_offset_pointer =
                        external_pointer + row_index * component_stride + col_index * bytes_per_subcomponent;
                }
                else
                {
                    member_offset_pointer =
                        external_pointer + col_index * component_stride + row_index * bytes_per_subcomponent;
                }
                ReadWords(member_offset_pointer, col_type.vector.elem_type_id, buffer_data);
            }
        }
    }
    else
    {
        // Assume everything else is tightly packed
        std::vector<uint32_t> base_type_ids;
        GetBaseTypeIDs(type_id, base_type_ids);
        size_t ext_ptr_offset = 0;
        for (auto base_type_id : base_type_ids)
        {
            const Type& base_type = GetTypeByTypeId(base_type_id);
            size_t      bytes_to_extract;

            if (base_type.kind == Type::Kind::Pointer)
            {
                bytes_to_extract = 8;
            }
            else
            {
                bytes_to_extract = std::ceil((double)base_type.scalar.width / 8.0);
            }

            size_t output_index = buffer_data.size();
            buffer_data.resize(output_index + std::ceil((double)bytes_to_extract / 4.0));
            std::memcpy(&(buffer_data[output_index]), external_pointer + ext_ptr_offset, bytes_to_extract);
            ext_ptr_offset += bytes_to_extract;
        }
    }
}

void SPIRVSimulator::WriteValue(std::byte* external_pointer, uint32_t type_id, const Value& value) const
{
    /*
    Writes the value stored in result_id to the external pointer
    */

    const Type& type = GetTypeByTypeId(type_id);

    assertmc(type.kind != Type::Kind::Void, "Attempt to write a void type to a buffer");

    if (type.kind == Type::Kind::Struct)
    {
        const std::shared_ptr<AggregateV>& agg_ptr = std::get<std::shared_ptr<AggregateV>>(value);

        uint32_t member_offset_index = 0;
        for (uint32_t member_type_id : struct_members_.at(type_id))
        {
            // They must have offset decorators
            assertmc(HasDecorator(type_id, member_offset_index, spv::Decoration::DecorationOffset),
                    "No offset decorator for input struct member");

            std::byte* member_offset_pointer =
                external_pointer + GetDecoratorLiteral(type_id, member_offset_index, spv::Decoration::DecorationOffset);

            WriteValue(member_offset_pointer, member_type_id, agg_ptr->elems[member_offset_index]);
            member_offset_index += 1;
        }
    }
    else if (type.kind == Type::Kind::Array || type.kind == Type::Kind::RuntimeArray)
    {
        // They must have a stride decorator (TODO: unless they contain blocks, but we can deal with that later)
        assertmc(HasDecorator(type_id, spv::Decoration::DecorationArrayStride),
                "No ArrayStride decorator for input array, check if this is a block array and add "
                "support for it if so");

        uint32_t array_stride = GetDecoratorLiteral(type_id, spv::Decoration::DecorationArrayStride);

        assertmc(type.array.length_id != 0,
                "Attempt to write out a runtime array, this should never happen");

        const std::shared_ptr<AggregateV>& agg_ptr = std::get<std::shared_ptr<AggregateV>>(value);

        uint64_t array_len = GetArrayLength(type.array.length_id);

        for (uint64_t array_index = 0; array_index < array_len; ++array_index)
        {
            std::byte* member_offset_pointer = external_pointer + array_stride * array_index;
            WriteValue(member_offset_pointer, type.array.elem_type_id, agg_ptr->elems[array_index]);
        }
    }
    else if (type.kind == Type::Kind::Matrix)
    {
        uint32_t struct_id      = 0;
        uint32_t member_literal = 0;
        uint32_t component_stride = 0;
        bool     row_major        = false;
        bool isMember = IsMemberOfStruct(type_id, struct_id, member_literal);
        if (isMember)
        {
            assertmc(HasDecorator(struct_id, member_literal, spv::Decoration::DecorationMatrixStride),
                    "No MatrixStride decorator for output matrix as a struct member");
            assertmc(HasDecorator(struct_id, member_literal, spv::Decoration::DecorationRowMajor) ||
                        HasDecorator(struct_id, member_literal, spv::Decoration::DecorationColMajor),
                    "No RowMajor or ColMajor decorator for output matrix as a struct member");
            component_stride = GetDecoratorLiteral(struct_id, member_literal, spv::Decoration::DecorationMatrixStride);
            row_major        = HasDecorator(struct_id, member_literal, spv::Decoration::DecorationRowMajor);
        }
        else
        {
            component_stride = GetMatrixColumnStride(type_id);
            row_major        = HasDecorator(type_id, spv::Decoration::DecorationRowMajor);
        }

        const Type& col_type = GetTypeByTypeId(type.matrix.col_type_id);
        assertmc(col_type.kind == Type::Kind::Vector, "Non-vector column type found in matrix");

        uint32_t col_count = type.matrix.col_count;
        uint32_t row_count = col_type.vector.elem_count;

        uint32_t bytes_per_subcomponent = std::ceil((double)(GetBitsizeOfType(col_type.vector.elem_type_id) / 8));

        const std::shared_ptr<MatrixV>& matrix_ptr = std::get<std::shared_ptr<MatrixV>>(value);

        for (uint64_t col_index = 0; col_index < col_count; ++col_index)
        {
            const std::shared_ptr<VectorV>& column_val =
                std::get<std::shared_ptr<VectorV>>(matrix_ptr->cols[col_index]);

            for (uint64_t row_index = 0; row_index < row_count; ++row_index)
            {
                std::byte* member_offset_pointer;
                if (row_major)
                {
                    member_offset_pointer =
                        external_pointer + row_index * component_stride + col_index * bytes_per_subcomponent;
                }
                else
                {
                    member_offset_pointer =
                        external_pointer + col_index * component_stride + row_index * bytes_per_subcomponent;
                }
                WriteValue(member_offset_pointer, col_type.vector.elem_type_id, column_val->elems[row_index]);
            }
        }
    }
    else if (type.kind == Type::Kind::Vector)
    {
        // TODO: More checks
        const std::shared_ptr<VectorV>& vector_ptr = std::get<std::shared_ptr<VectorV>>(value);

        const Type& elem_type = GetTypeByTypeId(type.vector.elem_type_id);

        uint32_t scalar_width = elem_type.scalar.width / 8;

        for (uint64_t elem_index = 0; elem_index < type.vector.elem_count; ++elem_index)
        {
            std::byte* member_offset_pointer = external_pointer + scalar_width * elem_index;
            WriteValue(member_offset_pointer, type.array.elem_type_id, vector_ptr->elems[elem_index]);
        }
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        uint32_t scalar_width = type.scalar.width / 8;
        uint64_t raw_value    = std::get<uint64_t>(value);

        std::memcpy(external_pointer, (const void*)(&raw_value), scalar_width);
    }
    else if (type.kind == Type::Kind::Int)
    {
        uint32_t scalar_width = type.scalar.width / 8;

        uint64_t raw_value;
        if (type.scalar.is_signed)
        {
            raw_value = bit_cast<uint64_t>(std::get<int64_t>(value));
        }
        else
        {
            raw_value = std::get<uint64_t>(value);
        }

        std::memcpy(external_pointer, (const void*)(&raw_value), scalar_width);
    }
    else if (type.kind == Type::Kind::Float)
    {
        uint32_t scalar_width = type.scalar.width / 8;
        uint64_t raw_value    = bit_cast<uint64_t>(std::get<double>(value));

        std::memcpy(external_pointer, (const void*)(&raw_value), scalar_width);
    }
    else
    {
        assertxc("Unhandled type in output writer");
    }
}

std::pair<std::byte*, uint64_t> SPIRVSimulator::ResolvePointerV(const PointerV& pointer_value) const
{
    /*
    Given a spirv-simulator pointer value, this will resolve it into a raw pointer.
    */
    std::byte* external_pointer = bit_cast<std::byte*>(pointer_value.pointer_handle);
    uint64_t offset  = 0;
    uint32_t type_id = pointer_value.base_type_id;

    const Type& pointer_type = GetTypeByTypeId(type_id);
    type_id                  = pointer_type.pointer.pointee_type_id;
    const Type* type         = &GetTypeByTypeId(type_id);

    assertmc(type->kind != Type::Kind::Void, "Attempt to extract a void type offset");

    uint32_t indirection_level = 0;

    for (uint32_t indirection_index : pointer_value.idx_path)
    {
        if (type->kind == Type::Kind::Struct)
        {
            if (HasDecorator(type_id, indirection_index, spv::Decoration::DecorationOffset))
            {
                offset += GetDecoratorLiteral(type_id, indirection_index, spv::Decoration::DecorationOffset);
            }
            else
            {
                for (auto member_index = 0; member_index < indirection_index; ++member_index)
                {
                    auto pre_mem_type = struct_members_.at(type_id)[member_index];
                    offset += GetBitsizeOfType(pre_mem_type) / 8;
                }
            }

            type_id = struct_members_.at(type_id)[indirection_index];
            type    = &GetTypeByTypeId(type_id);
        }
        else if (type->kind == Type::Kind::Array || type->kind == Type::Kind::RuntimeArray)
        {
            if (indirection_level == 0 &&
                (pointer_type.pointer.storage_class == spv::StorageClass::StorageClassUniform ||
                pointer_type.pointer.storage_class == spv::StorageClass::StorageClassUniformConstant ||
                pointer_type.pointer.storage_class == spv::StorageClass::StorageClassStorageBuffer))
            {
                // These are descriptor arrays, access them as arrays of pointers

                offset = indirection_index * 8;

                // Allow null to support empty inputs, resolve the pointer so chaining works
                if (external_pointer != nullptr)
                {
                    std::byte* tmp = nullptr;
                    std::memcpy(&tmp, external_pointer + offset, 8);
                    external_pointer = tmp;
                }

                offset = 0;
                type_id = type->array.elem_type_id;
                type    = &GetTypeByTypeId(type_id);
            }
            else
            {
                // Non descriptor array handling
                const Type* atype = &GetTypeByTypeId(type->array.elem_type_id);

                if (atype->kind == Type::Kind::Image ||
                    atype->kind == Type::Kind::Sampler ||
                    atype->kind == Type::Kind::SampledImage ||
                    atype->kind == Type::Kind::Opaque ||
                    atype->kind == Type::Kind::NamedBarrier ||
                    atype->kind == Type::Kind::AccelerationStructureKHR ||
                    atype->kind == Type::Kind::RayQueryKHR)
                {
                    // By default, treat these as pointers
                    uint32_t array_stride = 8;

                    if (HasDecorator(type_id, spv::Decoration::DecorationArrayStride))
                    {
                        // This is a descriptor buffer backed by real memory, it must have an array stride decorator.
                        uint32_t array_stride = GetDecoratorLiteral(type_id, spv::Decoration::DecorationArrayStride);
                    }

                    offset += indirection_index * array_stride;
                    type_id = type->array.elem_type_id;
                    type    = &GetTypeByTypeId(type_id);
                }
                else if (atype->kind == Type::Kind::RuntimeArray)
                {
                    // Should be illegal
                    assertxc("Attempt to index into array of RuntimeArray's, this should be illegal.");
                    return {nullptr, 0};
                }
                else
                {
                    uint32_t array_stride = HasDecorator(type_id, spv::Decoration::DecorationArrayStride) ? GetDecoratorLiteral(type_id, spv::Decoration::DecorationArrayStride) : std::ceil(GetBitsizeOfType(type->array.elem_type_id) / 8);
                    offset += indirection_index * array_stride;
                    type_id = type->array.elem_type_id;
                    type    = &GetTypeByTypeId(type_id);
                }
            }
        }
        else if (type->kind == Type::Kind::Matrix)
        {
            const uint32_t matrix_stride = GetMatrixColumnStride(type_id);

            offset += indirection_index * matrix_stride;
            type_id = type->matrix.col_type_id;
            type    = &GetTypeByTypeId(type_id);
        }
        else if (type->kind == Type::Kind::Vector)
        {
            type_id = type->vector.elem_type_id;
            type    = &GetTypeByTypeId(type->vector.elem_type_id);
            offset += indirection_index * std::ceil(type->scalar.width / 8.0);
        }
        else
        {
            // Crash, this should never happen
            assertxc("Pointer attempts to index a type that cant be indexed");
        }

        indirection_level += 1;
    }

    return {external_pointer, offset};
}


uint64_t SPIRVSimulator::GetPointerOffset(const PointerV& pointer_value) const
{
    /*
    Given a pointer, this will get the correct offset into the memory where its value resides (relative to its base).
    */
    uint64_t offset  = 0;
    uint32_t type_id = pointer_value.base_type_id;

    const Type& pointer_type = GetTypeByTypeId(type_id);
    type_id                  = pointer_type.pointer.pointee_type_id;
    const Type* type         = &GetTypeByTypeId(type_id);

    assertmc(type->kind != Type::Kind::Void, "Attempt to extract a void type offset");

    uint64_t idx_depth = 0;

    for (uint32_t indirection_index : pointer_value.idx_path)
    {
        if (type->kind == Type::Kind::Struct)
        {
            // They must have offset decorators
            assertmc(HasDecorator(type_id, indirection_index, spv::Decoration::DecorationOffset),
                    "No offset decorator for input struct member");

            offset += GetDecoratorLiteral(type_id, indirection_index, spv::Decoration::DecorationOffset);
            type_id = struct_members_.at(type_id)[indirection_index];
            type    = &GetTypeByTypeId(type_id);
        }
        else if (type->kind == Type::Kind::Array || type->kind == Type::Kind::RuntimeArray)
        {
            if (type->kind == Type::Kind::RuntimeArray && !(idx_depth == 0))
            {
                assertxc("Attempt to get pointer offset of multi dimensional pointer (it has indirection). This will create OOB scenarios and should not be done, do not call GetPointerOffset on pointers with multiple indirections.");
            }

            const Type* atype = &GetTypeByTypeId(type->array.elem_type_id);

            if (atype->kind == Type::Kind::Image ||
                atype->kind == Type::Kind::Sampler ||
                atype->kind == Type::Kind::SampledImage ||
                atype->kind == Type::Kind::Opaque ||
                atype->kind == Type::Kind::NamedBarrier ||
                atype->kind == Type::Kind::AccelerationStructureKHR ||
                atype->kind == Type::Kind::RayQueryKHR)
            {
                if (HasDecorator(type_id, spv::Decoration::DecorationArrayStride))
                {
                    // This is a descriptor buffer backed by real memory, it must have an array stride decorator.
                    uint32_t array_stride = GetDecoratorLiteral(type_id, spv::Decoration::DecorationArrayStride);
                    offset += indirection_index * array_stride;
                    type_id = type->array.elem_type_id;
                    type    = &GetTypeByTypeId(type_id);
                }
                else
                {
                    // If this contains handles and has no array stride, it is a logical array without memory backing
                    // This is a special case where we assume the input array is backed by user supplied pointers, or fetched using a callback
                    bool legal_access = pointer_value.idx_path.size() == 1 || (pointer_value.idx_path.size() == 2 && pointer_value.idx_path[0] == 0);
                    assertmc(legal_access, "Multi-level indirection for logical arrays is illegal. The input shader is broken or there is a bug in the simulator that lead to this");
                    return indirection_index * sizeof(void*);
                }
            }
            else
            {
                uint32_t array_stride = HasDecorator(type_id, spv::Decoration::DecorationArrayStride) ? GetDecoratorLiteral(type_id, spv::Decoration::DecorationArrayStride) : std::ceil(GetBitsizeOfType(type->array.elem_type_id) / 8);
                offset += indirection_index * array_stride;
                type_id = type->array.elem_type_id;
                type    = &GetTypeByTypeId(type_id);
            }
        }
        else if (type->kind == Type::Kind::Matrix)
        {
            const uint32_t matrix_stride = GetMatrixColumnStride(type_id);

            offset += indirection_index * matrix_stride;
            type_id = type->matrix.col_type_id;
            type    = &GetTypeByTypeId(type_id);
        }
        else if (type->kind == Type::Kind::Vector)
        {
            type_id = type->vector.elem_type_id;
            type    = &GetTypeByTypeId(type->vector.elem_type_id);
            offset += indirection_index * std::ceil(type->scalar.width / 8.0);
        }
        else
        {
            // Crash, this should never happen
            assertxc("Pointer attempts to index a type that cant be indexed");
        }

        idx_depth += 1;
    }

    return offset;
}

uint32_t SPIRVSimulator::GetTypeID(uint32_t result_id) const
{
    /*
    Given a result ID, return the type ID of the value it maps to.
    */

    size_t             instruction_index = GetInstructionIndexForResultId(result_id);
    const Instruction& instruction       = instructions_[instruction_index];

    bool has_result = false;
    bool has_type   = false;
    spv::HasResultAndType(instruction.opcode, &has_result, &has_type);

    if (has_type)
    {
        return instruction.words[1];
    }

    assertxc("No type found for result_id");
    return 0;
}

Value SPIRVSimulator::MakeScalar(uint32_t type_id, const uint32_t*& words) const
{
    const Type& type = GetTypeByTypeId(type_id);

    switch (type.kind)
    {
        case Type::Kind::Int:
        {
            assertmc(type.scalar.width <= 64, "We do not support types wider than 64 bits");

            if (type.scalar.width > 32)
            {
                if (type.scalar.is_signed)
                {
                    int64_t tmp_value;
                    std::memcpy(&tmp_value, words, 8);
                    words += 2;
                    return tmp_value;
                }
                else
                {
                    uint64_t tmp_value = (static_cast<uint64_t>(words[1]) << 32) | words[0];
                    words += 2;
                    return tmp_value;
                }
            }
            else
            {
                if (type.scalar.is_signed)
                {
                    int32_t tmp_value;
                    std::memcpy(&tmp_value, &words[0], 4);
                    words += 1;
                    return (int64_t)tmp_value;
                }
                else
                {
                    uint64_t tmp_value = (uint64_t)words[0];
                    words += 1;
                    return tmp_value;
                }
            }
        }
        case Type::Kind::BoolT:
        {
            // Just treat bools as uint64_t types for simplicity
            assertmc(type.scalar.width <= 64,
                    "Bool value with more than 64 bits detected, this is not handled at present");
            uint64_t tmp_value = (uint64_t)words[0];
            words += 1;
            return tmp_value;
        }
        case Type::Kind::Float:
        {
            assertmc(type.scalar.width <= 64, "We do not support types wider than 64 bits");
            if (type.scalar.width > 32)
            {
                double tmp_value;
                std::memcpy(&tmp_value, &words[0], 8);
                words += 2;
                return tmp_value;
            }
            else
            {
                float tmp_value;
                std::memcpy(&tmp_value, &words[0], 4);
                words += 1;
                return (double)tmp_value;
            }
        }
        default:
        {
            assertxc("Unsupported scalar type, instructions are possibly corrupt");
            return 0;
        }
    }
}

Value SPIRVSimulator::MakeDefault(uint32_t type_id, const uint32_t** initial_data)
{
    const Type& type = GetTypeByTypeId(type_id);

    switch (type.kind)
    {
        case Type::Kind::Int:
        case Type::Kind::Float:
        case Type::Kind::BoolT:
        {
            if (initial_data != nullptr)
            {
                return MakeScalar(type_id, *initial_data);
            }
            else
            {
                const uint32_t  empty_array[]{ 0, 0 };
                const uint32_t* buffer_pointer = empty_array;
                return MakeScalar(type_id, buffer_pointer);
            }
        }
        case Type::Kind::Image:
        {
            // Since we mostly ignore image data at present we set these to 0.
            // If we want to start using it in the future, we should handle bindless cases here
            // and initialize these using callbacks to translate the logical references to actual
            // buffer pointers and convert those to uint64_t values.
            return (uint64_t)(0);
        }
        case Type::Kind::Sampler:
        {
            return (uint64_t)0;
        }
        case Type::Kind::SampledImage:
        {
            SampledImageV new_sampled_image{ 0, 0 };
            return new_sampled_image;
        }
        case Type::Kind::Opaque:
        {
            return (uint64_t)0;
        }
        case Type::Kind::NamedBarrier:
        {
            assertxc("NamedBarrier is not supported by MakeDefault, implement it to continue.");
        }
        case Type::Kind::Vector:
        {
            auto vec = std::make_shared<VectorV>();
            vec->elems.reserve(type.vector.elem_count);
            for (uint32_t i = 0; i < type.vector.elem_count; ++i)
            {
                vec->elems.push_back(MakeDefault(type.vector.elem_type_id, initial_data));
            }

            return vec;
        }
        case Type::Kind::Matrix:
        {
            // We dont have to deal with col/row major here since we do that on buffer extraction
            auto matrix = std::make_shared<MatrixV>();
            matrix->cols.reserve(type.matrix.col_count);
            for (uint32_t i = 0; i < type.matrix.col_count; ++i)
            {
                Value mat_val = MakeDefault(type.matrix.col_type_id, initial_data);
                matrix->cols.push_back(mat_val);
            }

            return matrix;
        }
        case Type::Kind::CooperativeMatrixKHR:
        {
            auto coop_matrix = std::make_shared<MatrixV>();
            auto col_count = std::get<uint64_t>(GetValue(type.coopMatrix.col_count_id));
            auto row_count = std::get<uint64_t>(GetValue(type.coopMatrix.row_count_id));
            coop_matrix->cols.reserve(col_count);
            for (uint32_t i = 0; i < col_count; ++i)
            {
                auto vector = std::make_shared<VectorV>();
                vector->elems.reserve(row_count);
                for (uint32_t j = 0; j < row_count; ++j){
                    vector->elems.push_back(MakeDefault(type.coopMatrix.component_type_id, initial_data));
                }

                coop_matrix->cols.push_back(vector);
            }

            return coop_matrix;
        }
        case Type::Kind::Array:
        {
            uint64_t len       = GetArrayLength(type.array.length_id);
            auto     aggregate = std::make_shared<AggregateV>();
            aggregate->elems.reserve(len);
            for (uint32_t i = 0; i < len; ++i)
            {
                aggregate->elems.push_back(MakeDefault(type.array.elem_type_id, initial_data));
            }

            return aggregate;
        }
        case Type::Kind::RuntimeArray:
        {
            uint64_t len = 1;
            if (type.array.length_id != 0)
            {
                len = GetArrayLength(type.array.length_id);
            }

            auto aggregate = std::make_shared<AggregateV>();
            aggregate->elems.reserve(len);
            for (uint32_t i = 0; i < len; ++i)
            {
                aggregate->elems.push_back(MakeDefault(type.array.elem_type_id, initial_data));
            }

            return aggregate;
        }
        case Type::Kind::Struct:
        {
            auto structure = std::make_shared<AggregateV>();
            const auto& members = struct_members_.at(type_id);
            structure->elems.reserve(members.size());
            for (auto member : members)
            {
                structure->elems.push_back(MakeDefault(member, initial_data));
            }

            return structure;
        }
        case Type::Kind::Pointer:
        {
            if (type.pointer.storage_class == spv::StorageClass::StorageClassPhysicalStorageBuffer)
            {
                uint64_t pointer_value = 0;

                if (initial_data)
                {
                    std::memcpy(&pointer_value, reinterpret_cast<const std::byte*>(*initial_data), sizeof(uint64_t));
                }
                else
                {
                    if (verbose_)
                    {
                        std::cout << execIndent
                                  << "A pointer with StorageClassPhysicalStorageBuffer was default initialized without "
                                     "input buffer data available. The actual pointer address will be unknown (null)"
                                  << std::endl;
                    }
                }

                if (initial_data)
                {
                    (*initial_data) += 2;
                }

                const std::byte* remapped_pointer = RemapPhysicalToHostPointer(pointer_value);

                PointerV new_pointer{
                    bit_cast<uint64_t>(remapped_pointer), 0, type_id, 0, type.pointer.storage_class, {}
                };
                physical_address_pointers_.push_back(new_pointer);
                return new_pointer;
            }
            else
            {
                assertxc("Attempting to initialize a raw pointer whose storage class is not PhysicalStorageBuffer");
                return 0;
            }
        }
        case Type::Kind::AccelerationStructureKHR:
        case Type::Kind::RayQueryKHR:
        {
            if (initial_data && verbose_)
            {
                std::cout << "SPIR-V simulator: Cannot create RayQuery or AccelerationStructure with initial_data unless we know the size of the opaque types" << std::endl;
            }

            return (uint64_t)0;
        }
        case Type::Kind::TensorARM:
        {
            // This is just data and can be ignored
            return 0;
        }
        case Type::Kind::GraphARM:
        {
            // graph for how input tensors will be transformed to an output tensor
            // not needed since we don't simulate tensor transformations
            return (uint64_t)0;
        }
        default:
        {
            std::cout << (uint32_t)type.kind << std::endl;
            assertxc("Invalid input type to MakeDefault");
            return 0;
        }
    }
}

Value SPIRVSimulator::MakeNullValue(uint32_t result_id, uint32_t type_id)
{
    const Type& type = GetTypeByTypeId(type_id);
    Value result;
    switch (type.kind) {
        case Type::Kind::Pointer:
        {
            // storage class must not be physicalStorageBuffer
            assertmc(type.pointer.storage_class != spv::StorageClassPhysicalStorageBuffer &&
                type.pointer.storage_class != spv::StorageClassPhysicalStorageBufferEXT,
                "OpConstantNull - PyhsicalStorageBuffer not allowed");
            result = PointerV( 0, 0, type_id, result_id, type.pointer.storage_class, {} );
            break;
        }
        case Type::Kind::Array:
        case Type::Kind::RuntimeArray:
        {
            const uint64_t array_len = GetArrayLength(type.array.length_id);

            std::shared_ptr<AggregateV> array = std::make_shared<AggregateV>();
            for( size_t i = 0; i < array_len; ++i)
            {
                array->elems.push_back(MakeNullValue(result_id, type.array.elem_type_id));
            }
            result = array;
            break;
        }
        case Type::Kind::Struct:
        {
            std::shared_ptr<AggregateV> new_struct = std::make_shared<AggregateV>();
            const auto& members = struct_members_.at(type_id);
            // Walk the fields of the structure
            // and call MakeDefault without initial data
            for (const uint32_t& member_type_id : members)
            {
                new_struct->elems.push_back(MakeNullValue(result_id, member_type_id));
            }
            result = new_struct;
            break;
        }
        default:
        {
            result = MakeDefault(type_id, nullptr);
            break;
        }
    }
    return result;
}

static constexpr size_t kMaxTraceDataSources = 65536;

static bool AddDataSource(std::vector<DataSourceBits>&                      dst,
                          UnorderedSet<DataSourceBits, DataSourceBitsHash>& seen,
                          const DataSourceBits&                             source_bits,
                          bool                                              verbose)
{
    auto [it, inserted] = seen.emplace(source_bits);
    if (!inserted)
    {
        return true;
    }

    if (dst.size() >= kMaxTraceDataSources)
    {
        if (verbose)
        {
            std::cout << execIndent
                      << "Trace source budget exhausted while collecting provenance; truncating further growth"
                      << std::endl;
        }
        seen.erase(it);
        return false;
    }

    dst.push_back(source_bits);
    return true;
}

static bool AppendDataSources(std::vector<DataSourceBits>&                      dst,
                              UnorderedSet<DataSourceBits, DataSourceBitsHash>& seen,
                              const std::vector<DataSourceBits>&                src,
                              bool                                              verbose)
{
    if (src.empty())
    {
        return true;
    }

    for (const DataSourceBits& source_bits : src)
    {
        if (!AddDataSource(dst, seen, source_bits, verbose))
        {
            return false;
        }
    }
    return true;
}

static PointerLocationKey MakePointerLocationKey(const PointerV& pointer, uint64_t byte_offset)
{
    return PointerLocationKey{
        static_cast<uint32_t>(pointer.storage_class),
        pointer.base_result_id,
        pointer.pointer_handle,
        byte_offset,
        pointer.idx_path
    };
}

static inline bool IsExactSingletonRange(const DenseValueRangeInfo& range)
{
    return range.valid && range.min == range.max;
}

static bool TryGetNonNegativeIntegerTypeMax(const Type& type, uint64_t& out_max)
{
    if (type.kind != Type::Kind::Int || type.scalar.width == 0 || type.scalar.width > 64)
    {
        return false;
    }

    if (type.scalar.is_signed)
    {
        out_max = type.scalar.width == 64
                      ? static_cast<uint64_t>(std::numeric_limits<int64_t>::max())
                      : (uint64_t{ 1 } << (type.scalar.width - 1)) - 1;
    }
    else
    {
        out_max = type.scalar.width == 64
                      ? std::numeric_limits<uint64_t>::max()
                      : (uint64_t{ 1 } << type.scalar.width) - 1;
    }

    return true;
}

static bool CheckedAddForType(uint64_t lhs, uint64_t rhs, const Type& result_type, uint64_t& out)
{
    uint64_t result_type_max = 0;
    if (!TryGetNonNegativeIntegerTypeMax(result_type, result_type_max) ||
        lhs > result_type_max || rhs > result_type_max - lhs)
    {
        return false;
    }

    out = lhs + rhs;
    return true;
}

static bool CheckedSubForType(uint64_t lhs, uint64_t rhs, const Type& result_type, uint64_t& out)
{
    uint64_t result_type_max = 0;
    if (!TryGetNonNegativeIntegerTypeMax(result_type, result_type_max) ||
        lhs > result_type_max || rhs > result_type_max || lhs < rhs)
    {
        return false;
    }

    out = lhs - rhs;
    return true;
}

static bool CheckedMulForType(uint64_t lhs, uint64_t rhs, const Type& result_type, uint64_t& out)
{
    uint64_t result_type_max = 0;
    if (!TryGetNonNegativeIntegerTypeMax(result_type, result_type_max) ||
        (lhs != 0 && rhs > result_type_max / lhs))
    {
        return false;
    }

    out = lhs * rhs;
    return true;
}

static bool TryGetExactRangeCount(const DenseValueRangeInfo& range, uint64_t& out_count)
{
    if (!range.valid || !range.dense_range || range.stride == 0 || range.max < range.min)
    {
        return false;
    }

    const uint64_t span = range.max - range.min;
    if ((span % range.stride) != 0)
    {
        return false;
    }

    const uint64_t step_count = span / range.stride;
    if (step_count == std::numeric_limits<uint64_t>::max())
    {
        return false;
    }

    out_count = step_count + 1;
    return true;
}

static bool TryGetSpanElementAddress(const StridedElementSpan& span,
                                     uint64_t                  element_index,
                                     uint64_t&                 out)
{
    if (!span.valid || element_index >= span.count)
    {
        return false;
    }

    int64_t byte_offset = 0;
    if (!CheckedMulI64ByU64(span.byte_stride, element_index, byte_offset))
    {
        return false;
    }

    if (byte_offset >= 0)
    {
        return CheckedAddU64(span.first_address, static_cast<uint64_t>(byte_offset), out);
    }

    return CheckedSubU64(span.first_address, MagnitudeI64(byte_offset), out);
}

static bool ResizeChecked(std::vector<std::byte>& bytes, uint64_t requested_size)
{
    if (requested_size > static_cast<uint64_t>(bytes.max_size()))
    {
        return false;
    }

    bytes.resize(static_cast<size_t>(requested_size));
    return true;
}

static bool TryScaleInvocationAffine(const InvocationLinearizationInfo& affine,
                                     uint64_t                           factor,
                                     InvocationLinearizationInfo&       out)
{
    if (!affine.valid)
    {
        return false;
    }

    InvocationLinearizationInfo candidate = {};
    if (!CheckedMulI64ByU64(affine.value_at_dispatch_origin,
                            factor,
                            candidate.value_at_dispatch_origin))
    {
        return false;
    }

    for (uint32_t axis = 0; axis < 3; ++axis)
    {
        if (!CheckedMulI64ByU64(affine.workgroup_coefficients[axis],
                                factor,
                                candidate.workgroup_coefficients[axis]) ||
            !CheckedMulI64ByU64(affine.local_coefficients[axis],
                                factor,
                                candidate.local_coefficients[axis]))
        {
            return false;
        }
    }

    candidate.valid = true;
    out = candidate;
    return true;
}

// Prove that the additive value set of two ranges is one exact dense arithmetic progression.
// Singletons act as translations;
// Two non-singleton ranges require independent invocation axes and exact mixed-radix tiling.
// Failure leaves out unchanged so the caller can retain a conservative envelope.
static bool TryCombineIndependentInvocationRanges(const DenseValueRangeInfo& lhs,
                                                  const DenseValueRangeInfo& rhs,
                                                  DenseValueRangeInfo&       out)
{
    // Validate both input range and their host-width additive bounds.
    if (!lhs.valid || !rhs.valid || lhs.max < lhs.min || rhs.max < rhs.min)
    {
        return false;
    }

    uint64_t result_min = 0;
    uint64_t expected_result_max = 0;
    if (!CheckedAddU64(lhs.min, rhs.min, result_min) || !CheckedAddU64(lhs.max, rhs.max, expected_result_max))
    {
        return false;
    }

    const InvocationLinearizationInfo& lhs_linearization = lhs.invocation_linearization;
    const InvocationLinearizationInfo& rhs_linearization = rhs.invocation_linearization;

    // Reconstruct the candidate maximum from cardinality and stride.
    // Publish only when it exactly matches the independently computed additive bound.
    auto try_build_result = [&](uint64_t result_count, uint64_t result_stride) {
        if (result_count == 0 || result_stride == 0)
        {
            return false;
        }

        uint64_t result_span = 0;
        uint64_t result_max = 0;
        if (!CheckedMulU64(result_count - 1, result_stride, result_span) ||
            !CheckedAddU64(result_min, result_span, result_max) ||
            result_max != expected_result_max)
        {
            return false;
        }

        DenseValueRangeInfo candidate = {};
        candidate.valid = true;
        candidate.thread_dependent = lhs.thread_dependent || rhs.thread_dependent;
        candidate.dense_range = true;
        candidate.min = result_min;
        candidate.max = result_max;
        candidate.stride = result_stride;
        out = candidate;
        // Affine metadata is computed independently by the opcode-specific
        // propagation helper before the caller's final metadata commit.
        return true;
    };

    const bool lhs_is_singleton = IsExactSingletonRange(lhs);
    const bool rhs_is_singleton = IsExactSingletonRange(rhs);

    // A singleton introduces no varying dimension, so it needs neither dense
    // metadata nor independent provenance. The other range must still be exact.
    if (lhs_is_singleton && rhs_is_singleton)
    {
        return try_build_result(1, 1);
    }
    if (lhs_is_singleton)
    {
        uint64_t rhs_count = 0;
        if (!TryGetExactRangeCount(rhs, rhs_count))
        {
            return false;
        }
        return try_build_result(rhs_count, rhs.stride);
    }
    if (rhs_is_singleton)
    {
        uint64_t lhs_count = 0;
        if (!TryGetExactRangeCount(lhs, lhs_count))
        {
            return false;
        }
        return try_build_result(lhs_count, lhs.stride);
    }

    // Two varying ranges must derive from disjoint workgroup and local axes;
    // otherwise their Cartesian-product cardinality cannot be established.
    const uint8_t lhs_workgroup_mask = lhs_linearization.valid
                                       ? GetInvocationAxisMask(lhs_linearization.workgroup_coefficients)
                                       : 0;
    const uint8_t lhs_local_mask = lhs_linearization.valid
                                   ? GetInvocationAxisMask(lhs_linearization.local_coefficients)
                                   : 0;
    const uint8_t rhs_workgroup_mask = rhs_linearization.valid
                                       ? GetInvocationAxisMask(rhs_linearization.workgroup_coefficients)
                                       : 0;
    const uint8_t rhs_local_mask = rhs_linearization.valid
                                   ? GetInvocationAxisMask(rhs_linearization.local_coefficients)
                                   : 0;

    const bool lhs_has_provenance = lhs_workgroup_mask != 0 || lhs_local_mask != 0;
    const bool rhs_has_provenance = rhs_workgroup_mask != 0 || rhs_local_mask != 0;
    const bool workgroup_axes_overlap = (lhs_workgroup_mask & rhs_workgroup_mask) != 0;
    const bool local_axes_overlap = (lhs_local_mask & rhs_local_mask) != 0;

    if (!lhs_has_provenance || !rhs_has_provenance ||
        workgroup_axes_overlap || local_axes_overlap)
    {
        return false;
    }

    uint64_t lhs_count = 0;
    uint64_t rhs_count = 0;
    // Both non-singleton operands must be exact dense progressions.
    if (!TryGetExactRangeCount(lhs, lhs_count) || !TryGetExactRangeCount(rhs, rhs_count))
    {
        return false;
    }

    // The inner range must exactly fill one outer step. Strict equality proves
    // there are neither holes nor overlaps and preserves a one-to-one tiling.
    auto try_order = [&](const DenseValueRangeInfo& inner,
                         uint64_t                   inner_count,
                         const DenseValueRangeInfo& outer,
                         uint64_t                   outer_count) {
        uint64_t expected_outer_stride = 0;
        if (!CheckedMulU64(inner.stride, inner_count, expected_outer_stride) ||
            outer.stride != expected_outer_stride)
        {
            return false;
        }

        uint64_t result_count = 0;
        if (!CheckedMulU64(inner_count, outer_count, result_count))
        {
            return false;
        }
        return try_build_result(result_count, inner.stride);
    };

    // Addition is symmetric; accept either operand as the inner radix.
    if (try_order(lhs, lhs_count, rhs, rhs_count))
    {
        return true;
    }

    return try_order(rhs, rhs_count, lhs, lhs_count);
}

bool SPIRVSimulator::TryGetFixedNonNegativeIntegerScalar(uint32_t result_id, uint64_t& out_value) const
{
    const ValueMetadata& metadata = value_meta_[result_id];
    if (metadata.value_range.valid)
    {
        return false;
    }

    if (metadata.invocation_dependence != InvocationDependence::Invariant)
    {
        return false;
    }

    // A representative value cannot prove a fixed scalar when metadata marks it arbitrary or uninitialized.
    if ((metadata.flags & (SPS_FLAG_IS_ARBITRARY | SPS_FLAG_UNINITIALIZED)) != 0)
    {
        return false;
    }

    const Type& type = GetTypeByResultId(result_id);
    if (type.kind != Type::Kind::Int)
    {
        return false;
    }

    const Value& value = GetValue(result_id);
    if (const uint64_t* unsigned_value = std::get_if<uint64_t>(&value))
    {
        out_value = *unsigned_value;
        return true;
    }

    if (const int64_t* signed_value = std::get_if<int64_t>(&value))
    {
        if (*signed_value < 0)
        {
            return false;
        }

        out_value = static_cast<uint64_t>(*signed_value);
        return true;
    }

    return false;
}

bool SPIRVSimulator::TryGetInvocationAffineOperand(uint32_t operand_id,
                                                   InvocationLinearizationInfo& out) const
{
    const DenseValueRangeInfo& range = value_meta_[operand_id].value_range;

    if (range.valid && range.invocation_linearization.valid)
    {
        out = range.invocation_linearization;
        return true;
    }

    // Normalize an exact singleton range or a proven fixed scalar into a temporary constant affine operand.
    // This lets arithmetic combine constants with invocation-varying affine expressions without globally
    // publishing DenseValueRangeInfo for every constant value.
    uint64_t constant = 0;
    if (range.valid && range.min == range.max)
    {
        constant = range.min;
    }
    else if (!TryGetFixedNonNegativeIntegerScalar(operand_id, constant))
    {
        return false;
    }

    if (constant > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
    {
        return false;
    }

    InvocationLinearizationInfo candidate = {};
    candidate.valid = true;
    candidate.value_at_dispatch_origin = static_cast<int64_t>(constant);
    out = candidate;
    return true;
}

bool SPIRVSimulator::TryPropagateBinaryInvocationAffineAdd(
    uint32_t lhs_id,
    uint32_t rhs_id,
    InvocationLinearizationInfo& out) const
{
    InvocationLinearizationInfo lhs = {};
    InvocationLinearizationInfo rhs = {};
    if (!TryGetInvocationAffineOperand(lhs_id, lhs) || !TryGetInvocationAffineOperand(rhs_id, rhs))
    {
        return false;
    }

    InvocationLinearizationInfo candidate = {};
    if (!CheckedAddI64(lhs.value_at_dispatch_origin,
                       rhs.value_at_dispatch_origin,
                       candidate.value_at_dispatch_origin))
    {
        return false;
    }

    for (uint32_t axis = 0; axis < 3; ++axis)
    {
        if (!CheckedAddI64(lhs.workgroup_coefficients[axis],
                           rhs.workgroup_coefficients[axis],
                           candidate.workgroup_coefficients[axis]) ||
            !CheckedAddI64(lhs.local_coefficients[axis],
                           rhs.local_coefficients[axis],
                           candidate.local_coefficients[axis]))
        {
            return false;
        }
    }

    candidate.valid = true;
    out = candidate;
    return true;
}

bool SPIRVSimulator::TryPropagateBinaryInvocationAffineSub(
    uint32_t lhs_id,
    uint32_t rhs_id,
    InvocationLinearizationInfo& out) const
{
    InvocationLinearizationInfo lhs = {};
    InvocationLinearizationInfo rhs = {};
    if (!TryGetInvocationAffineOperand(lhs_id, lhs) || !TryGetInvocationAffineOperand(rhs_id, rhs))
    {
        return false;
    }

    InvocationLinearizationInfo candidate = {};
    if (!CheckedSubI64(lhs.value_at_dispatch_origin,
                       rhs.value_at_dispatch_origin,
                       candidate.value_at_dispatch_origin))
    {
        return false;
    }

    for (uint32_t axis = 0; axis < 3; ++axis)
    {
        if (!CheckedSubI64(lhs.workgroup_coefficients[axis],
                           rhs.workgroup_coefficients[axis],
                           candidate.workgroup_coefficients[axis]) ||
            !CheckedSubI64(lhs.local_coefficients[axis],
                           rhs.local_coefficients[axis],
                           candidate.local_coefficients[axis]))
        {
            return false;
        }
    }

    candidate.valid = true;
    out = candidate;
    return true;
}

bool SPIRVSimulator::TryBuildRangeFromInvocationAffine(
    const InvocationLinearizationInfo& affine,
    const Type&                        result_type,
    bool                               thread_dependent,
    DenseValueRangeInfo&               out_range) const
{
    if (!affine.valid || simulation_data_ == nullptr ||
        !simulation_data_->has_compute_num_workgroups ||
        !active_compute_local_size_.valid)
    {
        return false;
    }

    const std::array<uint64_t, 3> workgroup_extents = {
        simulation_data_->compute_num_workgroups.x,
        simulation_data_->compute_num_workgroups.y,
        simulation_data_->compute_num_workgroups.z
    };
    const std::array<uint64_t, 3> local_extents = {
        active_compute_local_size_.x,
        active_compute_local_size_.y,
        active_compute_local_size_.z
    };

    struct ActiveCoordinate
    {
        uint64_t step  = 0;
        uint64_t count = 0;
    };

    std::array<ActiveCoordinate, 6> active_coordinates = {};
    size_t                          active_count = 0;
    int64_t                         min_value = affine.value_at_dispatch_origin;
    int64_t                         max_value = affine.value_at_dispatch_origin;

    auto accumulate_coordinate = [&](int64_t coefficient, uint64_t extent) {
        // An empty dispatch has no represented invocation value set.
        if (extent == 0)
        {
            return false;
        }

        int64_t delta = 0;
        if (!CheckedMulI64ByU64(coefficient, extent - 1, delta))
        {
            return false;
        }

        if (delta < 0)
        {
            if (!CheckedAddI64(min_value, delta, min_value))
            {
                return false;
            }
        }
        else if (!CheckedAddI64(max_value, delta, max_value))
        {
            return false;
        }

        // extent==1 and coefficient==0 introduce no distinct value dimension.
        if (extent > 1 && coefficient != 0)
        {
            active_coordinates[active_count++] = { MagnitudeI64(coefficient), extent };
        }
        return true;
    };

    // Evaluate all six coordinate contributions to obtain the exact min/max of this affine expression
    // over the current rectangular dispatch domain.
    for (uint32_t axis = 0; axis < 3; ++axis)
    {
        if (!accumulate_coordinate(affine.workgroup_coefficients[axis], workgroup_extents[axis]) ||
            !accumulate_coordinate(affine.local_coefficients[axis], local_extents[axis]))
        {
            return false;
        }
    }

    uint64_t result_type_max = 0;
    if (min_value < 0 || max_value < min_value ||
        !TryGetNonNegativeIntegerTypeMax(result_type, result_type_max))
    {
        return false;
    }

    const uint64_t min_u64 = static_cast<uint64_t>(min_value);
    const uint64_t max_u64 = static_cast<uint64_t>(max_value);
    if (min_u64 > result_type_max || max_u64 > result_type_max)
    {
        return false;
    }

    // Publish the exact affine bounds first as a conservative non-dense range.
    // The following mixed-radix proof may upgrade this candidate to dense.
    DenseValueRangeInfo candidate = {};
    candidate.valid = true;
    candidate.thread_dependent = thread_dependent;
    candidate.dense_range = false;
    candidate.min = min_u64;
    candidate.max = max_u64;
    candidate.stride = 1;

    if (active_count == 0)
    {
        // Every coordinate either has extent one or has a zero coefficient,
        // so the affine expression is a singleton over this domain.
        candidate.dense_range = true;
        candidate.stride = 1;
        out_range = candidate;
        return true;
    }

    std::sort(
        active_coordinates.begin(),
        active_coordinates.begin() + active_count,
        [](const ActiveCoordinate& lhs, const ActiveCoordinate& rhs) {
            return lhs.step < rhs.step;
        });

    const uint64_t base_stride = active_coordinates[0].step;
    uint64_t accumulated_count = active_coordinates[0].count;
    bool dense_proved = base_stride != 0;

    for (size_t i = 1; dense_proved && i < active_count; ++i)
    {
        uint64_t expected_step = 0;
        uint64_t next_count = 0;
        if (!CheckedMulU64(base_stride, accumulated_count, expected_step) ||
            expected_step != active_coordinates[i].step ||
            !CheckedMulU64(accumulated_count, active_coordinates[i].count, next_count))
        {
            dense_proved = false;
            break;
        }
        accumulated_count = next_count;
    }

    if (dense_proved)
    {
        uint64_t expected_span = 0;
        dense_proved = CheckedMulU64(accumulated_count - 1, base_stride, expected_span) &&
                       expected_span == candidate.max - candidate.min;
    }

    if (dense_proved)
    {
        candidate.dense_range = true;
        candidate.stride = base_stride;
    }

    out_range = candidate;
    return true;
}

bool SPIRVSimulator::TryPropagateBinaryInvocationAffineMul(
    uint32_t lhs_id,
    uint32_t rhs_id,
    InvocationLinearizationInfo& out) const
{
    InvocationLinearizationInfo lhs = {};
    InvocationLinearizationInfo rhs = {};
    if (!TryGetInvocationAffineOperand(lhs_id, lhs) || !TryGetInvocationAffineOperand(rhs_id, rhs))
    {
        return false;
    }

    auto is_invocation_invariant_affine = [](const InvocationLinearizationInfo& candidate) {
        if (!candidate.valid)
        {
            return false;
        }

        for (uint32_t axis = 0; axis < 3; ++axis)
        {
            if (candidate.workgroup_coefficients[axis] != 0 || candidate.local_coefficients[axis] != 0)
            {
                return false;
            }
        }

        return true;
    };

    const bool lhs_invariant = is_invocation_invariant_affine(lhs);
    const bool rhs_invariant = is_invocation_invariant_affine(rhs);
    if (!lhs_invariant && !rhs_invariant)
    {
        // The product of two varying affine expressions is generally quadratic.
        return false;
    }

    const InvocationLinearizationInfo& affine = lhs_invariant ? rhs : lhs;
    const InvocationLinearizationInfo& invariant = lhs_invariant ? lhs : rhs;
    if (invariant.value_at_dispatch_origin < 0)
    {
        // V1 uses the existing non-negative numeric-range contract.
        return false;
    }

    return TryScaleInvocationAffine(affine, static_cast<uint64_t>(invariant.value_at_dispatch_origin), out);
}

void SPIRVSimulator::SetConstantInvocationDependence(uint32_t result_id)
{
    ValueMetadata& metadata = value_meta_[result_id];
    if ((metadata.flags & (SPS_FLAG_IS_ARBITRARY | SPS_FLAG_UNINITIALIZED)) == 0)
    {
        metadata.invocation_dependence = InvocationDependence::Invariant;
    }
}

uint64_t SPIRVSimulator::GetUIntScalarValue(uint32_t result_id) const
{
    const Value& value = GetValue(result_id);
    if (std::holds_alternative<uint64_t>(value))
    {
        return std::get<uint64_t>(value);
    }
    if (std::holds_alternative<int64_t>(value))
    {
        int64_t signed_value = std::get<int64_t>(value);
        assertmc(signed_value >= 0, "Expected non-negative integer value");
        return static_cast<uint64_t>(signed_value);
    }
    assertxc("Expected scalar integer value");
    return 0;
}

std::optional<ComputeLocalSize> SPIRVSimulator::TryDeriveComputeLocalSizeFromWorkgroupSizeBuiltin(
    uint32_t entry_point_function_id) const
{
    const auto model_it = entry_point_models_.find(entry_point_function_id);
    assertmc(model_it != entry_point_models_.end(),
             "SPIRV simulator: Selected entry point has no execution model");

    // TODO: BuiltIn WorkgroupSize is also valid for Task and Mesh execution models.
    // The simulator currently models workgroup geometry only for GLCompute.
    // Add Task/Mesh dispatch inputs and builtin range initialization before
    // enabling WorkgroupSize derivation for those execution models.
    if (model_it->second != spv::ExecutionModel::ExecutionModelGLCompute)
    {
        return std::nullopt;
    }

    std::optional<uint32_t> workgroup_size_result_id;
    for (const auto& [result_id, decoration_list] : decorators_)
    {
        for (const DecorationInfo& decoration : decoration_list)
        {
            if (decoration.kind != spv::Decoration::DecorationBuiltIn)
            {
                continue;
            }

            assertmc(!decoration.literals.empty(), "SPIRV simulator: BuiltIn decoration has no literal");
            const spv::BuiltIn builtin = static_cast<spv::BuiltIn>(decoration.literals[0]);
            if (builtin != spv::BuiltIn::BuiltInWorkgroupSize)
            {
                continue;
            }

            if (workgroup_size_result_id.has_value())
            {
                assertmc(*workgroup_size_result_id == result_id,
                         "SPIRV simulator: Multiple BuiltIn WorkgroupSize objects");
            }
            else
            {
                workgroup_size_result_id = result_id;
            }
        }
    }

    if (!workgroup_size_result_id.has_value())
    {
        return std::nullopt;
    }

    const uint32_t result_id = *workgroup_size_result_id;
    const Type&    vector_type = GetTypeByResultId(result_id);
    assertmc(vector_type.kind == Type::Kind::Vector,
             "SPIRV simulator: BuiltIn WorkgroupSize must be a vector");
    assertmc(vector_type.vector.elem_count == 3,
             "SPIRV simulator: BuiltIn WorkgroupSize must have three components");

    const Type& component_type = GetTypeByTypeId(vector_type.vector.elem_type_id);
    assertmc(component_type.kind == Type::Kind::Int,
             "SPIRV simulator: BuiltIn WorkgroupSize components must be integers");
    assertmc(component_type.scalar.width == 32,
             "SPIRV simulator: BuiltIn WorkgroupSize components must be 32-bit integers");

    // WorkgroupSize is authoritative when present; do not derive dispatch
    // geometry from a representative or uninitialized value.
    assertmc((GetFlags(result_id) & (SPS_FLAG_IS_ARBITRARY | SPS_FLAG_UNINITIALIZED)) == 0,
             "SPIRV simulator: BuiltIn WorkgroupSize must have an exact initialized value");

    const Value& value = GetValue(result_id);
    const auto*  vector_value = std::get_if<std::shared_ptr<VectorV>>(&value);
    assertmc(vector_value != nullptr && *vector_value != nullptr,
             "SPIRV simulator: BuiltIn WorkgroupSize has no evaluated vector value");

    const std::vector<Value>& components = (*vector_value)->elems;
    assertmc(components.size() == vector_type.vector.elem_count,
             "SPIRV simulator: Evaluated WorkgroupSize value does not match its vector type");

    auto read_component = [this](const Value& component) -> uint64_t {
        if (const uint64_t* unsigned_value = std::get_if<uint64_t>(&component))
        {
            assertmc(*unsigned_value != 0, "SPIRV simulator: WorkgroupSize component must be non-zero");
            return *unsigned_value;
        }

        if (const int64_t* signed_value = std::get_if<int64_t>(&component))
        {
            assertmc(*signed_value > 0, "SPIRV simulator: WorkgroupSize component must be positive");
            return static_cast<uint64_t>(*signed_value);
        }

        assertxc("SPIRV simulator: WorkgroupSize component is not an integer scalar");
        return 0;
    };

    ComputeLocalSize candidate;
    candidate.x = read_component(components[0]);
    candidate.y = read_component(components[1]);
    candidate.z = read_component(components[2]);
    candidate.valid = true;

    return candidate;
}

void SPIRVSimulator::DeriveActiveComputeLocalSize(uint32_t entry_point_function_id)
{
    active_compute_local_size_ = simulation_data_->compute_local_size;
    if (active_compute_local_size_.valid)
    {
        return;
    }

    const std::optional<ComputeLocalSize> workgroup_size =
        TryDeriveComputeLocalSizeFromWorkgroupSizeBuiltin(entry_point_function_id);
    if (workgroup_size.has_value())
    {
        active_compute_local_size_ = *workgroup_size;
        return;
    }

    const auto local_size_modes_it =
        entry_point_local_size_mode_instruction_indices_.find(entry_point_function_id);
    if (local_size_modes_it == entry_point_local_size_mode_instruction_indices_.end())
    {
        return;
    }

    std::optional<ComputeLocalSize> execution_mode_local_size;
    for (const size_t instruction_index : local_size_modes_it->second)
    {
        const Instruction& inst = instructions_[instruction_index];
        assertmc((inst.opcode == spv::Op::OpExecutionMode ||
                  inst.opcode == spv::Op::OpExecutionModeId) &&
                  inst.word_count >= 3 && inst.words[1] == entry_point_function_id,
                 "SPIRV simulator: Invalid indexed local-size execution mode");

        spv::ExecutionMode mode = static_cast<spv::ExecutionMode>(inst.words[2]);
        ComputeLocalSize candidate;
        if (mode == spv::ExecutionMode::ExecutionModeLocalSize)
        {
            assertmc(inst.opcode == spv::Op::OpExecutionMode, "SPIRV simulator: LocalSize must use OpExecutionMode");
            assertmc(inst.word_count == 6, "SPIRV simulator: LocalSize must have three components");

            candidate.x = inst.words[3];
            candidate.y = inst.words[4];
            candidate.z = inst.words[5];
        }
        else if (mode == spv::ExecutionMode::ExecutionModeLocalSizeId)
        {
            assertmc(inst.opcode == spv::Op::OpExecutionModeId, "SPIRV simulator: LocalSizeId must use OpExecutionModeId");
            assertmc(inst.word_count == 6, "SPIRV simulator: LocalSizeId must have three component IDs");

            auto read_component = [this](uint32_t component_id) -> uint64_t {
                const Type& component_type = GetTypeByResultId(component_id);
                assertmc(component_type.kind == Type::Kind::Int,
                         "SPIRV simulator: LocalSizeId component must be an integer scalar");

                // LocalSizeId is authoritative when present; reject inexact
                // metadata instead of deriving geometry from its representative value.
                assertmc((GetFlags(component_id) & (SPS_FLAG_IS_ARBITRARY | SPS_FLAG_UNINITIALIZED)) == 0,
                         "SPIRV simulator: LocalSizeId component must have an exact initialized value");

                const Instruction& defining_instruction = instructions_[GetInstructionIndexForResultId(component_id)];
                assertmc(IsConstantLikeOpcode(defining_instruction.opcode),
                         "SPIRV simulator: LocalSizeId component must be a constant instruction");

                const uint64_t component = GetUIntScalarValue(component_id);
                return component;
            };

            candidate.x = read_component(inst.words[3]);
            candidate.y = read_component(inst.words[4]);
            candidate.z = read_component(inst.words[5]);
        }
        else
        {
            continue;
        }

        assertmc(candidate.x != 0 && candidate.y != 0 && candidate.z != 0,
                 "SPIRV simulator: Local size components must be non-zero");
        candidate.valid = true;

        // SPIR-V permits at most one LocalSize, LocalSizeId, LocalSizeHint, or
        // LocalSizeHintId execution mode per entry point. Reject an invalid
        // module here rather than selecting a local-size declaration arbitrarily.
        assertmc(!execution_mode_local_size.has_value(),
                 "SPIRV simulator: Multiple local-size execution modes for one entry point");
        execution_mode_local_size = candidate;
    }

    if (execution_mode_local_size.has_value())
    {
        active_compute_local_size_ = *execution_mode_local_size;
    }
}

void SPIRVSimulator::CopyNonFlagValueMetadata(uint32_t target_rid, uint32_t source_rid)
{
    ValueMetadata& dst = value_meta_[target_rid];
    const ValueMetadata& src = value_meta_[source_rid];
    dst.value_range = src.value_range;
    dst.component_ranges = src.component_ranges;
    dst.subobject_scalar_ranges = src.subobject_scalar_ranges;
    dst.address_range_valid = src.address_range_valid;
    dst.address_range_min = src.address_range_min;
    dst.address_range_max = src.address_range_max;
    dst.address_range_stride = src.address_range_stride;
    dst.address_element_size = src.address_element_size;
}

void SPIRVSimulator::CopyWholeObjectStridedElementSpan(uint32_t target_rid, uint32_t source_rid)
{
    value_meta_[target_rid].strided_element_span = value_meta_[source_rid].strided_element_span;
}

void SPIRVSimulator::CopyWholeObjectElementwiseRelation(uint32_t target_rid, uint32_t source_rid)
{
    value_meta_[target_rid].elementwise_relation = value_meta_[source_rid].elementwise_relation;
}

void SPIRVSimulator::CopyInvocationDependenceMetadata(uint32_t target_rid, uint32_t source_rid)
{
    ValueMetadata& dst = value_meta_[target_rid];
    const ValueMetadata& src = value_meta_[source_rid];
    dst.invocation_dependence = src.invocation_dependence;
    dst.component_invocation_dependence = src.component_invocation_dependence;
    dst.subobject_invocation_dependence = src.subobject_invocation_dependence;
}

void SPIRVSimulator::FinalizeExternalLoadInvocationDependence(uint32_t result_id,
                                                              uint32_t pointer_id)
{
    const ValueMetadata& pointer_meta = value_meta_[pointer_id];
    ValueMetadata&       result_meta  = value_meta_[result_id];

    const PointerV& pointer = std::get<PointerV>(GetValue(pointer_id));
    if (pointer.storage_class == spv::StorageClass::StorageClassPushConstant &&
        pointer_meta.invocation_dependence == InvocationDependence::Invariant)
    {
        result_meta.invocation_dependence = InvocationDependence::Invariant;
        return;
    }

    if (pointer_meta.strided_element_span.valid ||
        pointer_meta.invocation_dependence == InvocationDependence::Varying)
    {
        // Either an exact invocation-to-slot mapping or an explicitly varying
        // external address is sufficient to classify the loaded whole value
        // as potentially varying. Keep the legacy signal for consumers which
        // have not migrated to the tri-state metadata yet.
        result_meta.invocation_dependence = InvocationDependence::Varying;
        result_meta.flags |= SPS_FLAG_THREAD_SPECIFIC;
    }
    else if (pointer_meta.invocation_dependence == InvocationDependence::Unknown &&
             (pointer_meta.flags & SPS_FLAG_THREAD_SPECIFIC) != 0)
    {
        // Preserve the legacy fallback without promoting Unknown to a
        // positive tri-state dependence proof.
        result_meta.flags |= SPS_FLAG_THREAD_SPECIFIC;
    }
}

void SPIRVSimulator::PropagateBitcastInvocationDependence(uint32_t    result_id,
                                                          uint32_t    operand_id,
                                                          const Type& result_type,
                                                          const Type& operand_type)
{
    struct BitcastDependenceShape
    {
        bool     is_vector       = false;
        uint32_t component_count = 0;
        uint32_t component_width = 0;
    };

    auto try_get_shape = [&](const Type& type) -> std::optional<BitcastDependenceShape> {
        if (type.kind == Type::Kind::Int || type.kind == Type::Kind::Float)
        {
            return BitcastDependenceShape{false, 1, type.scalar.width};
        }

        if (type.kind == Type::Kind::Pointer)
        {
            // The simulator currently models all pointers as 64-bit values.
            return BitcastDependenceShape{false, 1, 64};
        }

        if (type.kind == Type::Kind::Vector)
        {
            const Type& element_type = GetTypeByTypeId(type.vector.elem_type_id);
            if (element_type.kind != Type::Kind::Int && element_type.kind != Type::Kind::Float)
            {
                return std::nullopt;
            }

            return BitcastDependenceShape{true, type.vector.elem_count, element_type.scalar.width};
        }

        return std::nullopt;
    };

    ValueMetadata&       result_meta  = value_meta_[result_id];
    const ValueMetadata& operand_meta = value_meta_[operand_id];

    // Always remove stale dependence state before checking whether both bitcast
    // shapes are supported by this propagation proof.
    result_meta.invocation_dependence = InvocationDependence::Unknown;
    result_meta.component_invocation_dependence.clear();
    result_meta.subobject_invocation_dependence.clear();

    const std::optional<BitcastDependenceShape> result_shape  = try_get_shape(result_type);
    const std::optional<BitcastDependenceShape> operand_shape = try_get_shape(operand_type);
    if (!result_shape.has_value() || !operand_shape.has_value())
    {
        return;
    }

    const uint64_t result_total_bits = uint64_t{result_shape->component_count} * result_shape->component_width;
    const uint64_t operand_total_bits = uint64_t{operand_shape->component_count} * operand_shape->component_width;
    assertmc(result_total_bits == operand_total_bits, "OpBitcast dependence propagation requires equal total bit widths");

    // OpBitcast preserves the complete bit pattern, so whole-value dependence
    // is unchanged even when source and result component shapes differ.
    result_meta.invocation_dependence = operand_meta.invocation_dependence;
    if (result_meta.invocation_dependence == InvocationDependence::Varying)
    {
        result_meta.flags |= SPS_FLAG_THREAD_SPECIFIC;
    }

    // Scalar and pointer results have no component dependence metadata.
    if (!result_shape->is_vector)
    {
        return;
    }

    // OpBitcast can change component boundaries. Initialize every result component conservatively,
    // then rebuild its dependence from the source-to-result component mapping below.
    result_meta.component_invocation_dependence.assign(result_shape->component_count, InvocationDependence::Unknown);

    auto get_operand_component_dependence = [&](uint32_t component) -> InvocationDependence {
        if (operand_shape->is_vector)
        {
            return GetDirectComponentInvocationDependence(operand_meta, component);
        }

        assertmc(component == 0, "Scalar or pointer OpBitcast operand has one component");
        return operand_meta.invocation_dependence;
    };

    // Equal component shapes map one source component to one result component.
    if (operand_shape->component_count == result_shape->component_count)
    {
        assertmc(operand_shape->component_width == result_shape->component_width,
                 "Equal-count OpBitcast components must have equal widths");
        for (uint32_t component = 0; component < result_shape->component_count; ++component)
        {
            result_meta.component_invocation_dependence[component] = get_operand_component_dependence(component);
        }
        return;
    }

    // When one source component is split into several result components, each
    // bit slice conservatively inherits the source component's dependence.
    if (operand_shape->component_count < result_shape->component_count)
    {
        assertmc(result_shape->component_count % operand_shape->component_count == 0,
                 "OpBitcast split ratio must be integral");
        const uint32_t split_ratio = result_shape->component_count / operand_shape->component_count;
        assertmc(operand_shape->component_width == result_shape->component_width * split_ratio,
                 "OpBitcast split component widths do not match");

        for (uint32_t result_component = 0; result_component < result_shape->component_count; ++result_component)
        {
            const uint32_t operand_component = result_component / split_ratio;
            result_meta.component_invocation_dependence[result_component] = get_operand_component_dependence(operand_component);
        }
        return;
    }

    // When several complete source components are merged, summarize exactly
    // the consecutive source group that contributes to each result component.
    assertmc(operand_shape->component_count % result_shape->component_count == 0,
             "OpBitcast merge ratio must be integral");
    const uint32_t merge_ratio = operand_shape->component_count / result_shape->component_count;
    assertmc(result_shape->component_width == operand_shape->component_width * merge_ratio,
             "OpBitcast merged component widths do not match");

    for (uint32_t result_component = 0; result_component < result_shape->component_count; ++result_component)
    {
        std::vector<InvocationDependence> inputs;
        inputs.reserve(merge_ratio);
        const uint32_t first_operand_component = result_component * merge_ratio;
        for (uint32_t offset = 0; offset < merge_ratio; ++offset)
        {
            inputs.push_back(get_operand_component_dependence(first_operand_component + offset));
        }

        result_meta.component_invocation_dependence[result_component] = SummarizeInvocationDependence(inputs);
    }
}

bool SPIRVSimulator::TryBuildVectorShuffleComponentRanges(uint32_t result_id,
                                                          uint32_t vec1_id,
                                                          uint32_t vec2_id,
                                                          const Instruction& instruction)
{
    const ValueMetadata& src1 = value_meta_[vec1_id];
    const ValueMetadata& src2 = value_meta_[vec2_id];
    if (src1.component_ranges.empty() && src2.component_ranges.empty())
    {
        return false;
    }

    ValueMetadata& dst = value_meta_[result_id];
    dst.component_ranges.clear();

    const Type& vec1_type = GetTypeByResultId(vec1_id);
    const uint32_t vec1_width = vec1_type.vector.elem_count;

    for (uint32_t literal_index = 5; literal_index < instruction.word_count; ++literal_index)
    {
        const uint32_t selector = instruction.words[literal_index];
        if (selector == 0xFFFFFFFFu)
        {
            dst.component_ranges.push_back(DenseValueRangeInfo{});
            continue;
        }

        const DenseValueRangeInfo* selected = nullptr;
        if (selector < vec1_width)
        {
            if (selector < src1.component_ranges.size())
            {
                selected = &src1.component_ranges[selector];
            }
        }
        else
        {
            const uint32_t c = selector - vec1_width;
            if (c < src2.component_ranges.size())
            {
                selected = &src2.component_ranges[c];
            }
        }

        if (selected != nullptr)
        {
            dst.component_ranges.push_back(*selected);
        }
        else
        {
            dst.component_ranges.push_back(DenseValueRangeInfo{});
        }
    }

    return true;
}

void SPIRVSimulator::BuildVectorShuffleInvocationDependence(uint32_t           result_id,
                                                            uint32_t           vec1_id,
                                                            uint32_t           vec2_id,
                                                            const Instruction& instruction)
{
    const ValueMetadata& vec1_meta = value_meta_[vec1_id];
    const ValueMetadata& vec2_meta = value_meta_[vec2_id];

    const Type&    vec1_type  = GetTypeByResultId(vec1_id);
    const uint32_t vec1_width = vec1_type.vector.elem_count;

    std::vector<InvocationDependence> result_components;
    result_components.reserve(instruction.word_count - 5);

    // Project each selector independently from the two logically concatenated
    // source vectors. Undefined selectors have no source dependence proof.
    for (uint32_t literal_index = 5; literal_index < instruction.word_count; ++literal_index)
    {
        const uint32_t selector = instruction.words[literal_index];
        if (selector == 0xFFFFFFFFu)
        {
            result_components.push_back(InvocationDependence::Unknown);
            continue;
        }

        if (selector < vec1_width)
        {
            result_components.push_back(GetDirectComponentInvocationDependence(vec1_meta, selector));
            continue;
        }

        const uint32_t vec2_component = selector - vec1_width;
        result_components.push_back(GetDirectComponentInvocationDependence(vec2_meta, vec2_component));
    }

    ValueMetadata& result_meta = value_meta_[result_id];
    result_meta.component_invocation_dependence = std::move(result_components);

    // SetValue() has already cleared stale subobject metadata. Vector scalar
    // leaves are represented only by direct component metadata.
    result_meta.invocation_dependence = SummarizeInvocationDependence(result_meta.component_invocation_dependence);
}

void SPIRVSimulator::AppendSubobjectScalarRangesFromValue(std::vector<SubobjectScalarRangeEntry>& dst,
                                                          const std::vector<uint32_t>& prefix,
                                                          uint32_t source_id) const
{
    const ValueMetadata& src = value_meta_[source_id];
    const Type& src_type = GetTypeByResultId(source_id);

    // A scalar source becomes the leaf at the insertion prefix itself.
    if ((src_type.kind == Type::Kind::BoolT || src_type.kind == Type::Kind::Int || src_type.kind == Type::Kind::Float) &&
        src.value_range.valid)
    {
        dst.push_back(SubobjectScalarRangeEntry{ prefix, src.value_range });
    }

    // Vector component ranges become scalar leaves below the prefix.
    for (uint32_t c = 0; c < src.component_ranges.size(); ++c)
    {
        if (!src.component_ranges[c].valid)
        {
            continue;
        }
        std::vector<uint32_t> path = prefix;
        path.push_back(c);
        dst.push_back(SubobjectScalarRangeEntry{ std::move(path), src.component_ranges[c] });
    }

    // Preserve nested aggregate leaves by prepending the insertion prefix.
    for (const auto& entry : src.subobject_scalar_ranges)
    {
        std::vector<uint32_t> path = prefix;
        path.insert(path.end(), entry.path.begin(), entry.path.end());
        dst.push_back(SubobjectScalarRangeEntry{ std::move(path), entry.value_range });
    }
}

void SPIRVSimulator::AppendSubobjectInvocationDependenceFromValue(
    std::vector<SubobjectInvocationDependenceEntry>& dst,
    const std::vector<uint32_t>&                     prefix,
    uint32_t                                         source_id) const
{
    const ValueMetadata& src = value_meta_[source_id];
    const Type& src_type = GetTypeByResultId(source_id);

    if (src_type.kind == Type::Kind::BoolT ||
        src_type.kind == Type::Kind::Int ||
        src_type.kind == Type::Kind::Float)
    {
        dst.push_back(SubobjectInvocationDependenceEntry{ prefix, src.invocation_dependence });
        return;
    }

    if (src_type.kind == Type::Kind::Vector)
    {
        for (uint32_t component = 0; component < src.component_invocation_dependence.size(); ++component)
        {
            std::vector<uint32_t> path = prefix;
            path.push_back(component);
            dst.push_back(SubobjectInvocationDependenceEntry{ std::move(path), src.component_invocation_dependence[component] });
        }
        return;
    }

    if (src_type.kind == Type::Kind::Matrix ||
        src_type.kind == Type::Kind::Struct ||
        src_type.kind == Type::Kind::Array ||
        src_type.kind == Type::Kind::RuntimeArray)
    {
        for (const SubobjectInvocationDependenceEntry& entry : src.subobject_invocation_dependence)
        {
            std::vector<uint32_t> path = prefix;
            path.insert(path.end(), entry.path.begin(), entry.path.end());
            dst.push_back(SubobjectInvocationDependenceEntry{ std::move(path), entry.dependence });
        }
    }
}

// Append the complete statically enumerable scalar-leaf shape of type_id below prefix,
// assigning the same dependence to every leaf. Existing entries in dst are preserved
// so callers can build a larger aggregate incrementally.
void SPIRVSimulator::AppendUniformSubobjectInvocationDependenceForType(
    std::vector<SubobjectInvocationDependenceEntry>& dst,
    const std::vector<uint32_t>&                     prefix,
    uint32_t                                         type_id,
    InvocationDependence                             dependence) const
{
    const Type& type = GetTypeByTypeId(type_id);

    if (type.kind == Type::Kind::BoolT ||
        type.kind == Type::Kind::Int ||
        type.kind == Type::Kind::Float)
    {
        // A scalar is the leaf represented by the current path.
        dst.push_back(SubobjectInvocationDependenceEntry{ prefix, dependence });
        return;
    }

    if (type.kind == Type::Kind::Vector)
    {
        // Vector components are scalar leaves directly below the prefix.
        for (uint32_t component = 0; component < type.vector.elem_count; ++component)
        {
            std::vector<uint32_t> path = prefix;
            path.push_back(component);
            dst.push_back(SubobjectInvocationDependenceEntry{ std::move(path), dependence });
        }
        return;
    }

    if (type.kind == Type::Kind::Matrix)
    {
        // Matrix scalar leaves use a column-then-row path.
        const Type& column_type = GetTypeByTypeId(type.matrix.col_type_id);
        for (uint32_t column = 0; column < type.matrix.col_count; ++column)
        {
            for (uint32_t row = 0; row < column_type.vector.elem_count; ++row)
            {
                std::vector<uint32_t> path = prefix;
                path.push_back(column);
                path.push_back(row);
                dst.push_back(SubobjectInvocationDependenceEntry{ std::move(path), dependence });
            }
        }
        return;
    }

    if (type.kind == Type::Kind::Struct)
    {
        // Recurse through each member so nested composites expand to scalars.
        const std::vector<uint32_t>& member_type_ids = struct_members_.at(type_id);
        for (uint32_t member = 0; member < member_type_ids.size(); ++member)
        {
            std::vector<uint32_t> path = prefix;
            path.push_back(member);
            AppendUniformSubobjectInvocationDependenceForType(dst, path, member_type_ids[member], dependence);
        }
        return;
    }

    if (type.kind == Type::Kind::Array)
    {
        // Fixed-size arrays are statically enumerable; recurse through each element.
        const uint64_t element_count = GetArrayLength(type.array.length_id);
        for (uint32_t element = 0; element < element_count; ++element)
        {
            std::vector<uint32_t> path = prefix;
            path.push_back(element);
            AppendUniformSubobjectInvocationDependenceForType(dst, path, type.array.elem_type_id, dependence);
        }
        return;
    }

    // Runtime arrays and unsupported types have no complete type-level leaf
    // shape, so callers must use a conservative summary fallback.
}

void SPIRVSimulator::EraseSubobjectScalarRangesByPrefix(std::vector<SubobjectScalarRangeEntry>& entries,
                                                        const std::vector<uint32_t>& prefix) const
{
    entries.erase(std::remove_if(entries.begin(), entries.end(),
                                 [&](const SubobjectScalarRangeEntry& entry) {
                                     return PathStartsWith(entry.path, prefix);
                                 }),
                  entries.end());
}

void SPIRVSimulator::EraseSubobjectInvocationDependenceByPrefix(
    std::vector<SubobjectInvocationDependenceEntry>& entries,
    std::span<const uint32_t> prefix) const
{
    entries.erase(std::remove_if(entries.begin(), entries.end(),
                                 [&](const auto& entry) {
                                    return PathStartsWith(entry.path, prefix);
                                 }),
                entries.end());
}

StoredValueMetadataSnapshot SPIRVSimulator::MakeStoredValueMetadataSnapshot(uint32_t value_id) const
{
    const ValueMetadata& src = value_meta_[value_id];

    StoredValueMetadataSnapshot out = {};
    out.value_range = src.value_range;
    out.component_ranges = src.component_ranges;
    out.subobject_scalar_ranges = src.subobject_scalar_ranges;
    out.address_range_valid = src.address_range_valid;
    out.address_range_min = src.address_range_min;
    out.address_range_max = src.address_range_max;
    out.address_range_stride = src.address_range_stride;
    out.address_element_size = src.address_element_size;
    out.strided_element_span = src.strided_element_span;

    out.invocation_dependence = src.invocation_dependence;
    out.component_invocation_dependence = src.component_invocation_dependence;
    out.subobject_invocation_dependence = src.subobject_invocation_dependence;
    out.elementwise_relation = src.elementwise_relation;
    return out;
}

bool SPIRVSimulator::TryFindReachingStoreForPointer(const PointerV& pointer, uint32_t pointer_id, StoredValueRecord& out_record) const
{
    std::pair<std::byte*, uint64_t> resolved_pointer = ResolvePointerV(pointer);
    PointerLocationKey key = MakePointerLocationKey(pointer, resolved_pointer.second);

    auto by_location = values_stored_by_memory_location_.find(key);
    if (by_location != values_stored_by_memory_location_.end())
    {
        out_record = by_location->second;
        return true;
    }

    auto try_pointer_chain = [&](uint32_t start_id) -> bool {
        uint32_t current_id = start_id;
        uint32_t guard_count = 0;
        while (current_id != 0 && guard_count++ < 32)
        {
            auto by_id = values_stored_.find(current_id);
            if (by_id != values_stored_.end())
            {
                out_record = by_id->second;
                return true;
            }

            const Value& current_value = GetValue(current_id);
            if (!std::holds_alternative<PointerV>(current_value))
            {
                break;
            }

            const PointerV& current_pointer = std::get<PointerV>(current_value);
            if (current_pointer.base_result_id == 0 || current_pointer.base_result_id == current_id)
            {
                break;
            }

            current_id = current_pointer.base_result_id;
        }

        return false;
    };

    if (pointer.base_result_id != 0 && try_pointer_chain(pointer.base_result_id))
    {
        return true;
    }

    if (try_pointer_chain(pointer_id))
    {
        return true;
    }

    return false;
}

bool SPIRVSimulator::TryComputeProjectionPath(const PointerV& target_pointer,
                                              const PointerV& read_pointer,
                                              std::vector<uint32_t>& out_suffix_path) const
{
    out_suffix_path.clear();

    // Projection is only valid within the same pointer root, and the stored target
    // cannot be deeper in the aggregate than the object being read.
    if (target_pointer.storage_class != read_pointer.storage_class ||
        target_pointer.pointer_handle != read_pointer.pointer_handle ||
        target_pointer.base_type_id != read_pointer.base_type_id ||
        target_pointer.base_result_id != read_pointer.base_result_id ||
        target_pointer.idx_path.size() > read_pointer.idx_path.size())
    {
        return false;
    }

    // The stored target must be an ancestor of, or identical to, the read object.
    for (size_t i = 0; i < target_pointer.idx_path.size(); ++i)
    {
        if (target_pointer.idx_path[i] != read_pointer.idx_path[i])
        {
            return false;
        }
    }

    // The remaining indices describe how to project the stored metadata onto the
    // subobject selected by the read pointer.
    out_suffix_path.assign(read_pointer.idx_path.begin() + target_pointer.idx_path.size(), read_pointer.idx_path.end());
    return true;
}

bool SPIRVSimulator::StoredTargetsOverlap(const PointerV& lhs, const PointerV& rhs) const
{
    std::vector<uint32_t> suffix_path;
    return TryComputeProjectionPath(lhs, rhs, suffix_path) ||
           TryComputeProjectionPath(rhs, lhs, suffix_path);
}

void SPIRVSimulator::InvalidateOverlappingStoredValues(const PointerV& stored_pointer)
{
    std::vector<uint32_t> stale_pointer_ids;
    for (const auto& [pointer_id, record] : values_stored_)
    {
        if (StoredTargetsOverlap(stored_pointer, record.target_pointer))
        {
            stale_pointer_ids.push_back(pointer_id);
        }
    }
    for (uint32_t pointer_id : stale_pointer_ids)
    {
        values_stored_.erase(pointer_id);
    }

    std::vector<PointerLocationKey> stale_locations;
    for (const auto& [location, record] : values_stored_by_memory_location_)
    {
        if (StoredTargetsOverlap(stored_pointer, record.target_pointer))
        {
            stale_locations.push_back(location);
        }
    }
    for (const PointerLocationKey& location : stale_locations)
    {
        values_stored_by_memory_location_.erase(location);
    }
}

bool SPIRVSimulator::TryProjectAggregateSubobjectValueRange(uint32_t result_id,
                                                            const std::vector<DenseValueRangeInfo>& source_component_ranges,
                                                            const std::vector<SubobjectScalarRangeEntry>& source_subobject_ranges,
                                                            const std::vector<uint32_t>& selected_path)
{
    ValueMetadata& result_meta = value_meta_[result_id];
    const Type& result_type = GetTypeByResultId(result_id);

    const bool result_is_scalar =
        result_type.kind == Type::Kind::BoolT ||
        result_type.kind == Type::Kind::Int ||
        result_type.kind == Type::Kind::Float;

    const bool result_is_aggregate =
        result_type.kind == Type::Kind::Matrix ||
        result_type.kind == Type::Kind::Array ||
        result_type.kind == Type::Kind::RuntimeArray ||
        result_type.kind == Type::Kind::Struct;

    // First handle a direct vector component using the compact component
    // metadata representation.
    if (result_is_scalar && selected_path.size() == 1)
    {
        // Aggregate scalar members fall through to the subobject-path lookup below.
        const uint32_t component_index = selected_path[0];
        if (component_index < source_component_ranges.size() &&
            source_component_ranges[component_index].valid)
        {
            result_meta.value_range = source_component_ranges[component_index];
            return true;
        }
    }

    bool projected = false;

    for (const SubobjectScalarRangeEntry& entry : source_subobject_ranges)
    {
        if (!entry.value_range.valid)
        {
            continue;
        }

        // Ignore scalar leaves outside the selected source subtree.
        if (!PathStartsWith(entry.path, selected_path))
        {
            continue;
        }

        const size_t relative_path_size = entry.path.size() - selected_path.size();
        std::vector<uint32_t> relative_path(relative_path_size);
        std::copy_n(entry.path.end() - relative_path_size, relative_path_size, relative_path.begin());

        if (relative_path.empty())
        {
            if (!result_is_scalar)
            {
                // Defensive fallback for inconsistent source metadata.
                continue;
            }

            // Exact scalar leaf projection.
            result_meta.value_range = entry.value_range;
            return true;
        }

        if (result_is_scalar)
        {
            // Defensive fallback: a scalar result cannot have descendants.
            continue;
        }

        if (result_type.kind == Type::Kind::Vector)
        {
            if (relative_path.size() != 1)
            {
                // A vector component must be a direct scalar leaf.
                continue;
            }

            const uint32_t component_index = relative_path[0];
            if (component_index >= result_type.vector.elem_count)
            {
                // Malformed or inconsistent metadata must not be published.
                continue;
            }

            if (result_meta.component_ranges.size() < result_type.vector.elem_count)
            {
                result_meta.component_ranges.resize(result_type.vector.elem_count);
            }

            result_meta.component_ranges[component_index] = entry.value_range;
            projected = true;
            // One entry describes only one component of vector; keep collecting siblings if have.
            continue;
        }

        if (!result_is_aggregate)
        {
            // Defensive fallback for unsupported or inconsistent result kinds.
            continue;
        }

        // Preserve nested scalar leaves relative to the new aggregate root.
        result_meta.subobject_scalar_ranges.push_back(
            SubobjectScalarRangeEntry{ std::move(relative_path), entry.value_range });
        projected = true;
    }

    return projected;
}

// Project invocation-dependence metadata from the selected source subtree to
// the result root, preserving exact leaf proofs and conservative fallbacks.
void SPIRVSimulator::ProjectAggregateSubobjectInvocationDependence(uint32_t                     result_id,
                                                                   const ValueMetadata&         source_meta,
                                                                   const std::vector<uint32_t>& selected_path)
{
    ValueMetadata& result_meta = value_meta_[result_id];
    const Type&    result_type = GetTypeByResultId(result_id);

    const bool result_is_scalar =
        result_type.kind == Type::Kind::BoolT ||
        result_type.kind == Type::Kind::Int ||
        result_type.kind == Type::Kind::Float;
    const bool result_is_aggregate =
        result_type.kind == Type::Kind::Matrix ||
        result_type.kind == Type::Kind::Struct ||
        result_type.kind == Type::Kind::Array ||
        result_type.kind == Type::Kind::RuntimeArray;

    // Build the complete statically enumerable result shape as Unknown first,
    // so missing source proofs remain visible when summaries are rebuilt.
    if (result_type.kind == Type::Kind::Vector)
    {
        result_meta.component_invocation_dependence.assign(result_type.vector.elem_count,
                                                           InvocationDependence::Unknown);
    }
    else if (result_is_aggregate && result_type.kind != Type::Kind::RuntimeArray)
    {
        const uint32_t result_type_id = GetTypeID(result_id);

        // Initialize the complete scalar-leaf shape first. Source projection
        // overwrites exact matches and leaves unsupported paths as Unknown.
        AppendUniformSubobjectInvocationDependenceForType(
            result_meta.subobject_invocation_dependence, {}, result_type_id, InvocationDependence::Unknown);

        uint32_t component_count = 0;
        if (result_type.kind == Type::Kind::Matrix)
        {
            component_count = result_type.matrix.col_count;
        }
        else if (result_type.kind == Type::Kind::Struct)
        {
            component_count = static_cast<uint32_t>(struct_members_.at(result_type_id).size());
        }
        else if (result_type.kind == Type::Kind::Array)
        {
            component_count = static_cast<uint32_t>(GetArrayLength(result_type.array.length_id));
        }
        result_meta.component_invocation_dependence.assign(component_count, InvocationDependence::Unknown);
    }

    // Select source leaves below selected_path, remove that prefix, and write
    // exact matches into the result shape without importing sibling metadata.
    for (const SubobjectInvocationDependenceEntry& source_entry : source_meta.subobject_invocation_dependence)
    {
        if (!PathStartsWith(source_entry.path, selected_path))
        {
            continue;
        }

        const size_t relative_path_size = source_entry.path.size() - selected_path.size();
        std::vector<uint32_t> relative_path(relative_path_size);
        std::copy_n(source_entry.path.end() - relative_path_size, relative_path_size, relative_path.begin());

        // Exact scalar Invariant/Varying metadata is final. Unknown may still
        // be refined by a stronger direct-component or source-level proof.
        if (relative_path.empty())
        {
            if (!result_is_scalar)
            {
                continue;
            }
            result_meta.invocation_dependence = source_entry.dependence;
            if (source_entry.dependence != InvocationDependence::Unknown)
            {
                return;
            }
            continue;
        }

        if (result_is_scalar)
        {
            continue;
        }

        if (result_type.kind == Type::Kind::Vector)
        {
            if (relative_path.size() != 1)
            {
                continue;
            }
            const uint32_t component = relative_path[0];
            if (component >= result_meta.component_invocation_dependence.size())
            {
                continue;
            }
            result_meta.component_invocation_dependence[component] = source_entry.dependence;
            continue;
        }

        if (!result_is_aggregate || result_type.kind == Type::Kind::RuntimeArray)
        {
            continue;
        }

        // Non-vector aggregates already contain every expected relative leaf;
        // projection only updates the matching entry and never imports siblings.
        for (SubobjectInvocationDependenceEntry& result_entry : result_meta.subobject_invocation_dependence)
        {
            if (result_entry.path == relative_path)
            {
                result_entry.dependence = source_entry.dependence;
                break;
            }
        }
    }

    // A scalar prefers its exact projected leaf. If that was unavailable or Unknown,
    // fall back to a direct-component or whole-source Invariant proof.
    if (result_is_scalar)
    {
        if (selected_path.size() == 1)
        {
            result_meta.invocation_dependence = GetDirectComponentInvocationDependence(source_meta, selected_path[0]);
        }
        else if (source_meta.invocation_dependence == InvocationDependence::Invariant)
        {
            result_meta.invocation_dependence = InvocationDependence::Invariant;
        }
        return;
    }

    // Unsupported result kinds have no invocation-dependence projection.
    if (result_type.kind != Type::Kind::Vector && !result_is_aggregate)
    {
        return;
    }

    // Use exact direct-component metadata for a direct selection; otherwise
    // only a whole-source Invariant proof can describe the selected subtree.
    InvocationDependence selected_summary = InvocationDependence::Unknown;
    if (selected_path.size() == 1 && selected_path[0] < source_meta.component_invocation_dependence.size())
    {
        selected_summary = source_meta.component_invocation_dependence[selected_path[0]];
    }
    else if (source_meta.invocation_dependence == InvocationDependence::Invariant)
    {
        selected_summary = InvocationDependence::Invariant;
    }

    // A whole-subtree Invariant proof applies to every descendant. Reject
    // contradictory Varying metadata before filling all Unknown descendants.
    if (selected_summary == InvocationDependence::Invariant)
    {
        for (InvocationDependence& dependence : result_meta.component_invocation_dependence)
        {
            assertmc(dependence != InvocationDependence::Varying,
                     "SPIRV simulator: Invariant composite extract has a varying component");
            dependence = InvocationDependence::Invariant;
        }
        for (SubobjectInvocationDependenceEntry& entry : result_meta.subobject_invocation_dependence)
        {
            assertmc(entry.dependence != InvocationDependence::Varying,
                     "SPIRV simulator: Invariant composite extract has a varying subobject");
            entry.dependence = InvocationDependence::Invariant;
        }
    }

    if (result_type.kind == Type::Kind::RuntimeArray)
    {
        // Runtime arrays have no type-level element count, so only a reliable
        // summary for the selected whole value can be retained at this stage.
        result_meta.invocation_dependence = selected_summary;
        return;
    }

    // Rebuild each non-vector aggregate component from its complete leaf shape.
    if (result_type.kind != Type::Kind::Vector)
    {
        // The leaf shape is complete, so absent proofs participate as Unknown
        // when each direct component is summarized.
        for (uint32_t component = 0; component < result_meta.component_invocation_dependence.size(); ++component)
        {
            std::vector<InvocationDependence> component_leaves;
            for (const SubobjectInvocationDependenceEntry& entry : result_meta.subobject_invocation_dependence)
            {
                if (!entry.path.empty() && entry.path[0] == component)
                {
                    component_leaves.push_back(entry.dependence);
                }
            }
            result_meta.component_invocation_dependence[component] = SummarizeInvocationDependence(component_leaves);
        }
    }

    // Summarize all direct components. If that remains Unknown, retain a coarse
    // selected-subtree Varying proof without marking descendants as Varying.
    result_meta.invocation_dependence = SummarizeInvocationDependence(result_meta.component_invocation_dependence);

    if (result_meta.invocation_dependence == InvocationDependence::Unknown &&
        selected_summary == InvocationDependence::Varying)
    {
        result_meta.invocation_dependence = InvocationDependence::Varying;
    }
}

bool SPIRVSimulator::TrySetBuiltinValueAndMetadata(uint32_t result_id, const PointerV& pointer, uint32_t type_id)
{
    if (pointer.storage_class != spv::StorageClass::StorageClassInput || pointer.base_result_id == 0)
    {
        return false;
    }
    if (!HasDecorator(pointer.base_result_id, spv::Decoration::DecorationBuiltIn))
    {
        // TODO: Resolve BuiltIn decorations applied to interface-block members
        // through OpMemberDecorate and pointer.idx_path.
        return false;
    }

    spv::BuiltIn builtin = static_cast<spv::BuiltIn>(GetDecoratorLiteral(pointer.base_result_id, spv::Decoration::DecorationBuiltIn));
    const Type& result_type = GetTypeByTypeId(type_id);

    const uint64_t base_x = simulation_data_->base_workgroups.x;
    const uint64_t base_y = simulation_data_->base_workgroups.y;
    const uint64_t base_z = simulation_data_->base_workgroups.z;
    const uint64_t nx = std::max<uint64_t>(simulation_data_->compute_num_workgroups.x, 1);
    const uint64_t ny = std::max<uint64_t>(simulation_data_->compute_num_workgroups.y, 1);
    const uint64_t nz = std::max<uint64_t>(simulation_data_->compute_num_workgroups.z, 1);
    const uint64_t lx = std::max<uint64_t>(active_compute_local_size_.x, 1);
    const uint64_t ly = std::max<uint64_t>(active_compute_local_size_.y, 1);
    const uint64_t lz = std::max<uint64_t>(active_compute_local_size_.z, 1);

    auto make_uvec3 = [](uint64_t x, uint64_t y, uint64_t z) -> Value {
        auto vec = std::make_shared<VectorV>();
        vec->elems.push_back(x);
        vec->elems.push_back(y);
        vec->elems.push_back(z);
        return vec;
    };

    struct ComponentRangeInput
    {
        uint64_t min;
        uint64_t max;
        InvocationLinearizationInfo affine;
    };

    auto make_affine = [](uint64_t                       origin,
                          const std::array<uint64_t, 3>& workgroup_coefficients,
                          const std::array<uint64_t, 3>& local_coefficients) {
        InvocationLinearizationInfo affine = {};
        if (origin > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
        {
            return affine;
        }

        affine.value_at_dispatch_origin = static_cast<int64_t>(origin);
        for (uint32_t axis = 0; axis < 3; ++axis)
        {
            if (workgroup_coefficients[axis] > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
                local_coefficients[axis] > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
            {
                return InvocationLinearizationInfo{};
            }

            affine.workgroup_coefficients[axis] = static_cast<int64_t>(workgroup_coefficients[axis]);
            affine.local_coefficients[axis] = static_cast<int64_t>(local_coefficients[axis]);
        }
        affine.valid = true;
        return affine;
    };

    auto make_axis_affine = [&](uint64_t origin,
                                uint32_t axis,
                                uint64_t workgroup_coefficient,
                                uint64_t local_coefficient) {
        std::array<uint64_t, 3> workgroup_coefficients = { 0, 0, 0 };
        std::array<uint64_t, 3> local_coefficients = { 0, 0, 0 };
        workgroup_coefficients[axis] = workgroup_coefficient;
        local_coefficients[axis] = local_coefficient;
        return make_affine(origin, workgroup_coefficients, local_coefficients);
    };

    auto make_dense_range = [](uint64_t min_val,
                               uint64_t max_val,
                               const InvocationLinearizationInfo& affine = {}) {
        DenseValueRangeInfo range = { true, true, true, min_val, max_val, 1 };
        range.invocation_linearization = affine;
        return range;
    };

    auto set_scalar_range = [&](uint64_t min_val,
                                uint64_t max_val,
                                const InvocationLinearizationInfo& affine = {}) {
        ValueMetadata& meta = value_meta_[result_id];
        meta.flags |= SPS_FLAG_THREAD_SPECIFIC;
        meta.invocation_dependence = InvocationDependence::Varying;
        meta.value_range = make_dense_range(min_val, max_val, affine);
    };

    auto set_vector_linear_range = [&](uint64_t max_linear) {
        ValueMetadata& meta = value_meta_[result_id];
        meta.flags |= SPS_FLAG_THREAD_SPECIFIC;
        meta.invocation_dependence = InvocationDependence::Varying;
        meta.value_range = make_dense_range(0, max_linear);
    };

    auto set_component_ranges = [&](std::initializer_list<ComponentRangeInput> ranges) {
        ValueMetadata& meta = value_meta_[result_id];
        meta.flags |= SPS_FLAG_THREAD_SPECIFIC;
        meta.component_ranges.clear();
        meta.component_invocation_dependence.assign(ranges.size(), InvocationDependence::Varying);
        for (const auto& range : ranges)
        {
            meta.component_ranges.push_back(make_dense_range(range.min,
                                                             range.max,
                                                             range.affine));
        }
    };

    switch (builtin)
    {
        case spv::BuiltIn::BuiltInBaseInstance:
        case spv::BuiltIn::BuiltInBaseVertex:
        case spv::BuiltIn::BuiltInDrawIndex:
        {
            if (!simulation_data_->draw_parameters || !pointer.idx_path.empty() ||
                result_type.kind != Type::Kind::Int || result_type.scalar.width != 32)
            {
                return false;
            }

            const DrawParameters& draw = *simulation_data_->draw_parameters;
            uint32_t raw_value = 0;
            if (builtin == spv::BuiltIn::BuiltInBaseInstance)
            {
                raw_value = draw.base_instance;
            }
            else if (builtin == spv::BuiltIn::BuiltInBaseVertex)
            {
                raw_value = draw.base_vertex;
            }
            else
            {
                raw_value = draw.draw_index;
            }

            if (result_type.scalar.is_signed)
            {
                SetValue(result_id, static_cast<int64_t>(bit_cast<int32_t>(raw_value)));
            }
            else
            {
                SetValue(result_id, static_cast<uint64_t>(raw_value));
            }
            value_meta_[result_id].invocation_dependence = InvocationDependence::Invariant;
            return true;
        }
        case spv::BuiltIn::BuiltInInstanceIndex:
        {
            if (!simulation_data_->draw_instances || !pointer.idx_path.empty() ||
                result_type.kind != Type::Kind::Int || result_type.scalar.width != 32)
            {
                return false;
            }

            const DrawInstances& draw = *simulation_data_->draw_instances;
            if (draw.instance_count == 0)
            {
                return false;
            }

            const uint64_t first = draw.first_instance;
            const uint64_t last = first + draw.instance_count - 1;
            const uint64_t max_index = result_type.scalar.is_signed
                ? uint64_t(std::numeric_limits<int32_t>::max())
                : uint64_t(std::numeric_limits<uint32_t>::max());
            if (last > max_index)
            {
                return false;
            }

            if (result_type.scalar.is_signed)
            {
                SetValue(result_id, int64_t(first));
            }
            else
            {
                SetValue(result_id, first);
            }
            if (draw.instance_count == 1)
            {
                value_meta_[result_id].invocation_dependence = InvocationDependence::Invariant;
            }
            else
            {
                set_scalar_range(first, last);
            }
            return true;
        }
        case spv::BuiltIn::BuiltInVertexIndex:
        {
            if (!simulation_data_->draw_vertices || !pointer.idx_path.empty() ||
                result_type.kind != Type::Kind::Int || result_type.scalar.width != 32)
            {
                return false;
            }

            const DrawVertices& draw = *simulation_data_->draw_vertices;
            if (draw.vertex_count == 0)
            {
                return false;
            }

            const uint64_t first = draw.first_vertex;
            const uint64_t last = first + draw.vertex_count - 1;
            const uint64_t max_index = result_type.scalar.is_signed
                ? uint64_t(std::numeric_limits<int32_t>::max())
                : uint64_t(std::numeric_limits<uint32_t>::max());
            if (last > max_index)
            {
                return false;
            }

            if (result_type.scalar.is_signed)
            {
                SetValue(result_id, int64_t(first));
            }
            else
            {
                SetValue(result_id, first);
            }
            if (draw.vertex_count == 1)
            {
                value_meta_[result_id].invocation_dependence = InvocationDependence::Invariant;
            }
            else
            {
                set_scalar_range(first, last);
            }
            return true;
        }
        case spv::BuiltIn::BuiltInNumWorkgroups:
        {
            if (simulation_data_->has_compute_num_workgroups == false)
            {
                return false;
            }

            if (result_type.kind == Type::Kind::Vector)
            {
                SetValue(result_id, make_uvec3(nx, ny, nz));

                ValueMetadata& result_meta = value_meta_[result_id];
                result_meta.invocation_dependence = InvocationDependence::Invariant;
                result_meta.component_invocation_dependence.assign(3, InvocationDependence::Invariant);
                return true;
            }

            if (result_type.kind == Type::Kind::Int && pointer.idx_path.size() == 1)
            {
                const uint32_t component = pointer.idx_path[0];
                if (component == 0)
                {
                    SetValue(result_id, nx);
                    value_meta_[result_id].invocation_dependence = InvocationDependence::Invariant;
                    return true;
                }
                if (component == 1)
                {
                    SetValue(result_id, ny);
                    value_meta_[result_id].invocation_dependence = InvocationDependence::Invariant;
                    return true;
                }
                if (component == 2)
                {
                    SetValue(result_id, nz);
                    value_meta_[result_id].invocation_dependence = InvocationDependence::Invariant;
                    return true;
                }
            }
            return false;
        }
        case spv::BuiltIn::BuiltInWorkgroupId:
            if (!simulation_data_->has_compute_num_workgroups)
            {
                return false;
            }
            if (result_type.kind == Type::Kind::Vector)
            {
                SetValue(result_id, make_uvec3(base_x, base_y, base_z));
                set_component_ranges({
                    { base_x, base_x + nx - 1, make_axis_affine(base_x, 0, 1, 0) },
                    { base_y, base_y + ny - 1, make_axis_affine(base_y, 1, 1, 0) },
                    { base_z, base_z + nz - 1, make_axis_affine(base_z, 2, 1, 0) },
                });
                set_vector_linear_range(SaturatingMulU64(SaturatingMulU64(nx, ny), nz) - 1);
                return true;
            }
            if (result_type.kind == Type::Kind::Int && pointer.idx_path.size() == 1)
            {
                const uint32_t c = pointer.idx_path[0];
                if (c == 0) { SetValue(result_id, uint64_t(base_x)); set_scalar_range(base_x, base_x + nx - 1, make_axis_affine(base_x, 0, 1, 0)); return true; }
                if (c == 1) { SetValue(result_id, uint64_t(base_y)); set_scalar_range(base_y, base_y + ny - 1, make_axis_affine(base_y, 1, 1, 0)); return true; }
                if (c == 2) { SetValue(result_id, uint64_t(base_z)); set_scalar_range(base_z, base_z + nz - 1, make_axis_affine(base_z, 2, 1, 0)); return true; }
            }
            break;
        case spv::BuiltIn::BuiltInLocalInvocationId:
            if (!active_compute_local_size_.valid)
            {
                return false;
            }
            if (result_type.kind == Type::Kind::Vector)
            {
                SetValue(result_id, make_uvec3(0, 0, 0));
                set_component_ranges({
                    { 0, lx - 1, make_axis_affine(0, 0, 0, 1) },
                    { 0, ly - 1, make_axis_affine(0, 1, 0, 1) },
                    { 0, lz - 1, make_axis_affine(0, 2, 0, 1) },
                });
                set_vector_linear_range(SaturatingMulU64(SaturatingMulU64(lx, ly), lz) - 1);
                return true;
            }
            if (result_type.kind == Type::Kind::Int && pointer.idx_path.size() == 1)
            {
                const uint32_t c = pointer.idx_path[0];
                if (c == 0) { SetValue(result_id, uint64_t(0)); set_scalar_range(0, lx - 1, make_axis_affine(0, 0, 0, 1)); return true; }
                if (c == 1) { SetValue(result_id, uint64_t(0)); set_scalar_range(0, ly - 1, make_axis_affine(0, 1, 0, 1)); return true; }
                if (c == 2) { SetValue(result_id, uint64_t(0)); set_scalar_range(0, lz - 1, make_axis_affine(0, 2, 0, 1)); return true; }
            }
            break;
        case spv::BuiltIn::BuiltInGlobalInvocationId:
            if (!simulation_data_->has_compute_num_workgroups || !active_compute_local_size_.valid)
            {
                return false;
            }
            if (result_type.kind == Type::Kind::Vector)
            {
                const uint64_t origin_x = SaturatingMulU64(base_x, lx);
                const uint64_t origin_y = SaturatingMulU64(base_y, ly);
                const uint64_t origin_z = SaturatingMulU64(base_z, lz);
                SetValue(result_id, make_uvec3(origin_x, origin_y, origin_z));
                set_component_ranges({
                    { origin_x, SaturatingMulU64(base_x + nx, lx) - 1, make_axis_affine(origin_x, 0, lx, 1) },
                    { origin_y, SaturatingMulU64(base_y + ny, ly) - 1, make_axis_affine(origin_y, 1, ly, 1) },
                    { origin_z, SaturatingMulU64(base_z + nz, lz) - 1, make_axis_affine(origin_z, 2, lz, 1) },
                });
                const uint64_t gx = SaturatingMulU64(nx, lx);
                const uint64_t gy = SaturatingMulU64(ny, ly);
                const uint64_t gz = SaturatingMulU64(nz, lz);
                set_vector_linear_range(SaturatingMulU64(SaturatingMulU64(gx, gy), gz) - 1);
                return true;
            }
            if (result_type.kind == Type::Kind::Int && pointer.idx_path.size() == 1)
            {
                const uint32_t c = pointer.idx_path[0];
                if (c == 0) { uint64_t min_v = SaturatingMulU64(base_x, lx); SetValue(result_id, min_v); set_scalar_range(min_v, SaturatingMulU64(base_x + nx, lx) - 1, make_axis_affine(min_v, 0, lx, 1)); return true; }
                if (c == 1) { uint64_t min_v = SaturatingMulU64(base_y, ly); SetValue(result_id, min_v); set_scalar_range(min_v, SaturatingMulU64(base_y + ny, ly) - 1, make_axis_affine(min_v, 1, ly, 1)); return true; }
                if (c == 2) { uint64_t min_v = SaturatingMulU64(base_z, lz); SetValue(result_id, min_v); set_scalar_range(min_v, SaturatingMulU64(base_z + nz, lz) - 1, make_axis_affine(min_v, 2, lz, 1)); return true; }
            }
            break;
        case spv::BuiltIn::BuiltInLocalInvocationIndex:
        {
            if (!active_compute_local_size_.valid)
            {
                return false;
            }
            const uint64_t total = SaturatingMulU64(SaturatingMulU64(lx, ly), lz);
            const uint64_t local_z_coefficient = SaturatingMulU64(lx, ly);
            SetValue(result_id, uint64_t(0));
            set_scalar_range(0,
                             total ? total - 1 : 0,
                             make_affine(0, { 0, 0, 0 }, { 1, lx, local_z_coefficient }));
            return true;
        }
        default:
            break;
    }

    return false;
}

void SPIRVSimulator::PropagateElementwiseBinaryInvocationDependence(uint32_t result_id,
                                                                    uint32_t lhs_id,
                                                                    uint32_t rhs_id)
{
    ValueMetadata& result_meta = value_meta_[result_id];
    const ValueMetadata& lhs_meta = value_meta_[lhs_id];
    const ValueMetadata& rhs_meta = value_meta_[rhs_id];

    const Type& result_type = GetTypeByResultId(result_id);
    if (result_type.kind == Type::Kind::Int)
    {
        result_meta.invocation_dependence = CombineInvocationDependence(lhs_meta.invocation_dependence, rhs_meta.invocation_dependence);
        result_meta.component_invocation_dependence.clear();
        result_meta.subobject_invocation_dependence.clear();
        return;
    }

    if (result_type.kind == Type::Kind::Vector)
    {
        const Type& component_type = GetTypeByTypeId(result_type.vector.elem_type_id);
        if (component_type.kind != Type::Kind::Int)
        {
            return;
        }

        std::vector<InvocationDependence> result_components;
        result_components.reserve(result_type.vector.elem_count);

        for (uint32_t component = 0; component < result_type.vector.elem_count; ++component)
        {
            const InvocationDependence lhs_dependence = GetDirectComponentInvocationDependence(lhs_meta, component);
            const InvocationDependence rhs_dependence = GetDirectComponentInvocationDependence(rhs_meta, component);
            result_components.push_back(CombineInvocationDependence(lhs_dependence, rhs_dependence));
        }

        result_meta.component_invocation_dependence = std::move(result_components);
        result_meta.invocation_dependence = SummarizeInvocationDependence(result_meta.component_invocation_dependence);
        result_meta.subobject_invocation_dependence.clear();
    }
}

bool SPIRVSimulator::IsUnsignedDivisorNonZero(uint32_t divisor_id) const
{
    const ValueMetadata& divisor_meta = value_meta_[divisor_id];

    // A positive lower bound proves that every divisor in the invocation domain is non-zero.
    if (divisor_meta.value_range.valid && divisor_meta.value_range.min > 0)
    {
        return true;
    }

    // Without a range proof, a representative value applies to the whole domain only when the divisor is invariant.
    if (divisor_meta.invocation_dependence != InvocationDependence::Invariant)
    {
        return false;
    }

    // Invariance does not make an arbitrary or uninitialized representative value exact.
    if ((divisor_meta.flags & (SPS_FLAG_IS_ARBITRARY | SPS_FLAG_UNINITIALIZED)) != 0)
    {
        return false;
    }

    // Check the original SSA value, not the temporary zero-to-one replacement used to continue simulation.
    const Value&    divisor          = GetValue(divisor_id);
    const uint64_t* unsigned_divisor = std::get_if<uint64_t>(&divisor);
    return unsigned_divisor != nullptr && *unsigned_divisor != 0;
}

bool SPIRVSimulator::IsUnsignedDivisorComponentNonZero(uint32_t divisor_id, uint32_t component) const
{
    const ValueMetadata& divisor_meta = value_meta_[divisor_id];
    if (component < divisor_meta.component_ranges.size())
    {
        const DenseValueRangeInfo& component_range = divisor_meta.component_ranges[component];
        if (component_range.valid && component_range.min > 0)
        {
            return true;
        }
    }

    if (GetDirectComponentInvocationDependence(divisor_meta, component) != InvocationDependence::Invariant)
    {
        return false;
    }

    if ((divisor_meta.flags & (SPS_FLAG_IS_ARBITRARY | SPS_FLAG_UNINITIALIZED)) != 0)
    {
        return false;
    }

    const Value& divisor        = GetValue(divisor_id);
    const auto*  divisor_vector = std::get_if<std::shared_ptr<VectorV>>(&divisor);
    if (divisor_vector == nullptr || *divisor_vector == nullptr || component >= (*divisor_vector)->elems.size())
    {
        return false;
    }

    const uint64_t* unsigned_divisor = std::get_if<uint64_t>(&(*divisor_vector)->elems[component]);
    return unsigned_divisor != nullptr && *unsigned_divisor != 0;
}

void SPIRVSimulator::PropagateElementwiseUnsignedDivModInvocationDependence(uint32_t result_id,
                                                                            uint32_t dividend_id,
                                                                            uint32_t divisor_id)
{
    ValueMetadata&       result_meta   = value_meta_[result_id];
    const ValueMetadata& dividend_meta = value_meta_[dividend_id];
    const ValueMetadata& divisor_meta  = value_meta_[divisor_id];

    const Type& result_type = GetTypeByResultId(result_id);
    if (result_type.kind == Type::Kind::Int)
    {
        if (IsUnsignedDivisorNonZero(divisor_id))
        {
            result_meta.invocation_dependence =
                CombineInvocationDependence(dividend_meta.invocation_dependence, divisor_meta.invocation_dependence);
        }
        else
        {
            result_meta.invocation_dependence = InvocationDependence::Unknown;
        }

        result_meta.component_invocation_dependence.clear();
        result_meta.subobject_invocation_dependence.clear();
        return;
    }

    if (result_type.kind == Type::Kind::Vector)
    {
        std::vector<InvocationDependence> result_components;
        result_components.reserve(result_type.vector.elem_count);

        for (uint32_t component = 0; component < result_type.vector.elem_count; ++component)
        {
            if (IsUnsignedDivisorComponentNonZero(divisor_id, component))
            {
                const InvocationDependence dividend_dependence =
                    GetDirectComponentInvocationDependence(dividend_meta, component);
                const InvocationDependence divisor_dependence =
                    GetDirectComponentInvocationDependence(divisor_meta, component);
                result_components.push_back(CombineInvocationDependence(dividend_dependence, divisor_dependence));
            }
            else
            {
                result_components.push_back(InvocationDependence::Unknown);
            }
        }

        result_meta.component_invocation_dependence = std::move(result_components);
        result_meta.invocation_dependence = SummarizeInvocationDependence(result_meta.component_invocation_dependence);
        result_meta.subobject_invocation_dependence.clear();
    }
}

void SPIRVSimulator::PropagateBinaryRangeAdd(uint32_t result_id, uint32_t lhs_id, uint32_t rhs_id)
{
    const ValueMetadata& a = value_meta_[lhs_id];
    const ValueMetadata& b = value_meta_[rhs_id];
    const DenseValueRangeInfo& a_range = a.value_range;
    const DenseValueRangeInfo& b_range = b.value_range;
    if (!a_range.valid && !b_range.valid)
    {
        return;
    }

    const Type& result_type = GetTypeByResultId(result_id);
    if (result_type.kind != Type::Kind::Int)
    {
        return;
    }

    uint64_t a_fixed_value = 0;
    uint64_t b_fixed_value = 0;
    const bool a_is_fixed = TryGetFixedNonNegativeIntegerScalar(lhs_id, a_fixed_value);
    const bool b_is_fixed = TryGetFixedNonNegativeIntegerScalar(rhs_id, b_fixed_value);

    // Each operand must have either a valid range or a proven fixed value.
    // Otherwise its zero-initialized fixed value must not be used as a bound.
    if ((!a_range.valid && !a_is_fixed) ||
        (!b_range.valid && !b_is_fixed))
    {
        return;
    }

    DenseValueRangeInfo out_range = {};
    InvocationLinearizationInfo affine = {};
    const bool affine_valid = TryPropagateBinaryInvocationAffineAdd(lhs_id, rhs_id, affine);
    const bool affine_range_proved = affine_valid &&
                                     TryBuildRangeFromInvocationAffine(affine,
                                                                    result_type,
                                                                    a_range.thread_dependent || b_range.thread_dependent,
                                                                    out_range);

    if (!affine_range_proved)
    {
        uint64_t a_min = a_range.valid ? a_range.min : a_fixed_value;
        uint64_t a_max = a_range.valid ? a_range.max : a_min;
        uint64_t b_min = b_range.valid ? b_range.min : b_fixed_value;
        uint64_t b_max = b_range.valid ? b_range.max : b_min;

        out_range.thread_dependent = a_range.thread_dependent || b_range.thread_dependent;
        out_range.dense_range = false;
        out_range.stride = 1;
        if (!CheckedAddForType(a_min, b_min, result_type, out_range.min) ||
            !CheckedAddForType(a_max, b_max, result_type, out_range.max))
        {
            return;
        }
        out_range.valid = true;

        if (a_range.valid && b_is_fixed)
        {
            // Adding a fixed scalar is an exact translation.
            if (IsExactSingletonRange(a_range))
            {
                out_range.dense_range = true;
                out_range.stride = 1;
            }
            else if (a_range.dense_range)
            {
                out_range.dense_range = true;
                out_range.stride = a_range.stride;
            }
        }
        else if (a_is_fixed && b_range.valid)
        {
            // Addition is commutative; preserve the ranged rhs metadata.
            if (IsExactSingletonRange(b_range))
            {
                out_range.dense_range = true;
                out_range.stride = 1;
            }
            else if (b_range.dense_range)
            {
                out_range.dense_range = true;
                out_range.stride = b_range.stride;
            }
        }
        else if (a_range.valid && b_range.valid)
        {
            DenseValueRangeInfo combined_range = {};
            if (TryCombineIndependentInvocationRanges(a_range, b_range, combined_range))
            {
                // The helper returns the complete exact numeric range proof.
                out_range = combined_range;
            }
            // Otherwise keep the checked min/max envelope already stored in
            // out_range, with dense=false and stride=1.
        }
    }

    if (affine_valid && out_range.valid)
    {
        out_range.invocation_linearization = affine;
    }

    ValueMetadata& out = value_meta_[result_id];
    out.value_range = out_range;
}

void SPIRVSimulator::PropagateBinaryRangeSub(uint32_t result_id, uint32_t lhs_id, uint32_t rhs_id)
{
    const ValueMetadata& a = value_meta_[lhs_id];
    const ValueMetadata& b = value_meta_[rhs_id];
    const DenseValueRangeInfo& a_range = a.value_range;
    const DenseValueRangeInfo& b_range = b.value_range;
    if (!a_range.valid && !b_range.valid)
    {
        return;
    }

    const Type& result_type = GetTypeByResultId(result_id);
    if (result_type.kind != Type::Kind::Int)
    {
        return;
    }

    uint64_t a_fixed_value = 0;
    uint64_t b_fixed_value = 0;
    const bool a_is_fixed = TryGetFixedNonNegativeIntegerScalar(lhs_id, a_fixed_value);
    const bool b_is_fixed = TryGetFixedNonNegativeIntegerScalar(rhs_id, b_fixed_value);

    if ((!a_range.valid && !a_is_fixed) ||
        (!b_range.valid && !b_is_fixed))
    {
        return;
    }

    DenseValueRangeInfo out_range = {};
    InvocationLinearizationInfo affine = {};
    const bool affine_valid = TryPropagateBinaryInvocationAffineSub(lhs_id, rhs_id, affine);
    const bool affine_range_proved = affine_valid &&
                                     TryBuildRangeFromInvocationAffine(affine,
                                                                    result_type,
                                                                    a_range.thread_dependent || b_range.thread_dependent,
                                                                    out_range);

    if (!affine_range_proved)
    {
        uint64_t a_min = a_range.valid ? a_range.min : a_fixed_value;
        uint64_t a_max = a_range.valid ? a_range.max : a_min;
        uint64_t b_min = b_range.valid ? b_range.min : b_fixed_value;
        uint64_t b_max = b_range.valid ? b_range.max : b_min;

        out_range.thread_dependent = a_range.thread_dependent || b_range.thread_dependent;
        out_range.dense_range = false;
        out_range.stride = 1;
        if (!CheckedSubForType(a_min, b_max, result_type, out_range.min) ||
            !CheckedSubForType(a_max, b_min, result_type, out_range.max))
        {
            return;
        }
        out_range.valid = true;

        if (a_range.valid && b_is_fixed)
        {
            // Subtracting a fixed scalar is an exact downward translation.
            if (IsExactSingletonRange(a_range))
            {
                out_range.dense_range = true;
                out_range.stride = 1;
            }
            else if (a_range.dense_range)
            {
                out_range.dense_range = true;
                out_range.stride = a_range.stride;
            }
        }
        else if (a_is_fixed && b_range.valid)
        {
            // A fixed lhs reflects the ranged rhs without changing its stride.
            if (IsExactSingletonRange(b_range))
            {
                out_range.dense_range = true;
                out_range.stride = 1;
            }
            else if (b_range.dense_range)
            {
                out_range.dense_range = true;
                out_range.stride = b_range.stride;
            }
        }
        else if (a_range.valid && b_range.valid)
        {
            DenseValueRangeInfo normalized_lhs = a_range;
            DenseValueRangeInfo normalized_rhs = b_range;

            uint64_t normalized_lhs_max = 0;
            uint64_t normalized_rhs_max = 0;
            if (CheckedSubForType(a_max, b_max, result_type, normalized_lhs_max) &&
                CheckedSubForType(b_max, b_min, result_type, normalized_rhs_max))
            {
                normalized_lhs.min = out_range.min;
                normalized_lhs.max = normalized_lhs_max;
                normalized_rhs.min = 0;
                normalized_rhs.max = normalized_rhs_max;

                DenseValueRangeInfo combined_range = {};
                if (TryCombineIndependentInvocationRanges(normalized_lhs, normalized_rhs, combined_range))
                {
                    out_range = combined_range;
                }
            }
            // If exact combination cannot be proved, keep the checked min/max
            // envelope already stored in out_range, with dense=false and stride=1.
        }
    }

    if (affine_valid && out_range.valid)
    {
        out_range.invocation_linearization = affine;
    }

    ValueMetadata& out = value_meta_[result_id];
    out.value_range = out_range;
}

void SPIRVSimulator::PropagateBinaryRangeMul(uint32_t result_id, uint32_t lhs_id, uint32_t rhs_id)
{
    const ValueMetadata& a = value_meta_[lhs_id];
    const ValueMetadata& b = value_meta_[rhs_id];
    const DenseValueRangeInfo& a_range = a.value_range;
    const DenseValueRangeInfo& b_range = b.value_range;
    if (!a_range.valid && !b_range.valid)
    {
        return;
    }

    const Type& result_type = GetTypeByResultId(result_id);
    if (result_type.kind != Type::Kind::Int)
    {
        return;
    }

    uint64_t a_fixed_value = 0;
    uint64_t b_fixed_value = 0;
    const bool a_is_fixed = TryGetFixedNonNegativeIntegerScalar(lhs_id, a_fixed_value);
    const bool b_is_fixed = TryGetFixedNonNegativeIntegerScalar(rhs_id, b_fixed_value);

    if ((!a_range.valid && !a_is_fixed) ||
        (!b_range.valid && !b_is_fixed))
    {
        return;
    }

    const bool a_is_fixed_zero = a_is_fixed && a_fixed_value == 0;
    const bool b_is_fixed_zero = b_is_fixed && b_fixed_value == 0;
    if (a_is_fixed_zero || b_is_fixed_zero)
    {
        const DenseValueRangeInfo& source_range = a_range.valid ? a_range : b_range;

        DenseValueRangeInfo out_range = {};
        out_range.valid = true;
        out_range.thread_dependent = source_range.thread_dependent;
        out_range.dense_range = true;
        out_range.min = 0;
        out_range.max = 0;
        out_range.stride = 1;

        InvocationLinearizationInfo affine = {};
        if (TryPropagateBinaryInvocationAffineMul(lhs_id, rhs_id, affine))
        {
            out_range.invocation_linearization = affine;
        }

        value_meta_[result_id].value_range = out_range;
        return;
    }

    uint64_t a_min = a_range.valid ? a_range.min : a_fixed_value;
    uint64_t a_max = a_range.valid ? a_range.max : a_min;
    uint64_t b_min = b_range.valid ? b_range.min : b_fixed_value;
    uint64_t b_max = b_range.valid ? b_range.max : b_min;

    DenseValueRangeInfo out_range = {};
    out_range.thread_dependent = a_range.thread_dependent || b_range.thread_dependent;
    out_range.dense_range = false;
    out_range.stride = 1;
    if (!CheckedMulForType(a_min, b_min, result_type, out_range.min) ||
        !CheckedMulForType(a_max, b_max, result_type, out_range.max))
    {
        return;
    }
    out_range.valid = true;

    const bool a_is_singleton_range = IsExactSingletonRange(a_range);
    const bool b_is_singleton_range = IsExactSingletonRange(b_range);

    if (a_range.valid && b_is_fixed)
    {
        if (a_is_singleton_range)
        {
            out_range.dense_range = true;
            out_range.stride = 1;
        }
        else if (a_range.dense_range &&
                 CheckedMulForType(a_range.stride, b_fixed_value, result_type, out_range.stride))
        {
            out_range.dense_range = true;
        }
    }
    else if (a_is_fixed && b_range.valid)
    {
        if (b_is_singleton_range)
        {
            out_range.dense_range = true;
            out_range.stride = 1;
        }
        else if (b_range.dense_range &&
                 CheckedMulForType(b_range.stride, a_fixed_value, result_type, out_range.stride))
        {
            out_range.dense_range = true;
        }
    }
    else if (a_range.valid && b_range.valid)
    {
        // Only singleton cases below can prove an exact dense product. Two
        // non-singleton ranges generally do not multiply into an exact
        // arithmetic progression, so their checked envelope remains non-dense.
        if (a_is_singleton_range && b_is_singleton_range)
        {
            out_range.dense_range = true;
            out_range.stride = 1;
        }
        else if (a_is_singleton_range)
        {
            if (a_range.min == 0)
            {
                out_range.dense_range = true;
                out_range.stride = 1;
            }
            else if (b_range.dense_range &&
                     CheckedMulForType(b_range.stride, a_range.min, result_type, out_range.stride))
            {
                out_range.dense_range = true;
            }
        }
        else if (b_is_singleton_range)
        {
            if (b_range.min == 0)
            {
                out_range.dense_range = true;
                out_range.stride = 1;
            }
            else if (a_range.dense_range &&
                     CheckedMulForType(a_range.stride, b_range.min, result_type, out_range.stride))
            {
                out_range.dense_range = true;
            }
        }
    }

    InvocationLinearizationInfo affine = {};
    if (TryPropagateBinaryInvocationAffineMul(lhs_id, rhs_id, affine))
    {
        out_range.invocation_linearization = affine;
    }

    ValueMetadata& out = value_meta_[result_id];
    out.value_range = out_range;
}

void SPIRVSimulator::PropagateBinaryRangeDiv(uint32_t result_id, uint32_t lhs_id, uint32_t rhs_id)
{
    const ValueMetadata& a = value_meta_[lhs_id];
    const ValueMetadata& b = value_meta_[rhs_id];
    const DenseValueRangeInfo& a_range = a.value_range;
    const DenseValueRangeInfo& b_range = b.value_range;
    if (!a_range.valid || b_range.valid)
    {
        return;
    }
    if (GetTypeByResultId(result_id).kind != Type::Kind::Int)
    {
        return;
    }
    uint64_t divisor = GetUIntScalarValue(rhs_id);
    if (divisor == 0)
    {
        return;
    }

    ValueMetadata& out = value_meta_[result_id];
    out.flags |= SPS_FLAG_THREAD_SPECIFIC;
    out.value_range = DenseValueRangeInfo{
        true,
        a_range.thread_dependent,
        false,
        a_range.min / divisor,
        a_range.max / divisor,
        1,
    };
}

void SPIRVSimulator::PropagateBinaryRangeMod(uint32_t result_id, uint32_t lhs_id, uint32_t rhs_id)
{
    const ValueMetadata& a = value_meta_[lhs_id];
    const ValueMetadata& b = value_meta_[rhs_id];
    const DenseValueRangeInfo& a_range = a.value_range;
    const DenseValueRangeInfo& b_range = b.value_range;
    if (!a_range.valid || b_range.valid)
    {
        return;
    }
    if (GetTypeByResultId(result_id).kind != Type::Kind::Int)
    {
        return;
    }
    uint64_t mod = GetUIntScalarValue(rhs_id);
    if (mod == 0)
    {
        return;
    }

    ValueMetadata& out = value_meta_[result_id];
    out.flags |= SPS_FLAG_THREAD_SPECIFIC;
    out.value_range = DenseValueRangeInfo{
        true,
        a_range.thread_dependent,
        false,
        0,
        mod - 1,
        1,
    };
}

bool SPIRVSimulator::CanWriteValueTypeCarryHandlePayload(const Type& type) const
{
    switch (type.kind)
    {
        case Type::Kind::Int:
            // Handles can be represented as one integer or split across an
            // integer vector, array, or aggregate.
            return true;
        case Type::Kind::AccelerationStructureKHR:
            return true;
        case Type::Kind::Pointer:
            return type.pointer.storage_class == spv::StorageClass::StorageClassPhysicalStorageBuffer;
        case Type::Kind::Vector:
            return CanWriteValueTypeCarryHandlePayload(GetTypeByTypeId(type.vector.elem_type_id));
        case Type::Kind::Array:
        case Type::Kind::RuntimeArray:
            return CanWriteValueTypeCarryHandlePayload(GetTypeByTypeId(type.array.elem_type_id));
        case Type::Kind::Struct:
        {
            const auto members_it = struct_members_.find(type.structure.id);
            if (members_it == struct_members_.end())
            {
                return false;
            }
            for (uint32_t member_type_id : members_it->second)
            {
                if (CanWriteValueTypeCarryHandlePayload(GetTypeByTypeId(member_type_id)))
                {
                    return true;
                }
            }
            return false;
        }
        default:
            return false;
    }
}

bool SPIRVSimulator::TryGetRuntimeArrayLength(const PointerV& runtime_array_pointer,
                                               uint64_t&       out_length) const
{
    out_length = 0;

    if (simulation_data_ == nullptr || runtime_array_pointer.pointer_handle == 0)
    {
        return false;
    }

    const uint64_t array_offset = GetPointerOffset(runtime_array_pointer);
    if (array_offset > std::numeric_limits<size_t>::max())
    {
        return false;
    }

    const auto pointer_it = simulation_data_->rt_array_lengths.find(runtime_array_pointer.pointer_handle);
    if (pointer_it == simulation_data_->rt_array_lengths.end())
    {
        return false;
    }

    const auto offset_it = pointer_it->second.find(static_cast<size_t>(array_offset));
    if (offset_it == pointer_it->second.end())
    {
        return false;
    }

    out_length = static_cast<uint64_t>(offset_it->second);
    return true;
}

SPIRVSimulator::DenseAccessChainIndexAnalysis SPIRVSimulator::AnalyzeDenseAccessChainIndexes(
    std::span<const uint32_t> index_ids,
    size_t                    result_path_size) const
{
    DenseAccessChainIndexAnalysis analysis;
    bool                          indexes_supported = true;
    uint32_t                      dynamic_index_id  = 0;
    size_t                        dynamic_index_offset = 0;

    // Select the one invocation-varying index that defines the affine address
    // dimension. Every other index must be proved to be a fixed non-negative
    // integer; absence of the legacy thread-specific flag is not such a proof.
    for (size_t index_offset = 0; index_offset < index_ids.size(); ++index_offset)
    {
        const uint32_t index_id = index_ids[index_offset];
        const InvocationDependence index_dependence = value_meta_[index_id].invocation_dependence;

        analysis.dependence = CombineInvocationDependence(analysis.dependence, index_dependence);

        if (index_dependence == InvocationDependence::Varying)
        {
            if (dynamic_index_id != 0)
            {
                // One range cannot describe two independently varying index
                // dimensions. Keep scanning to retain their combined pointer
                // dependence for fallback handling.
                indexes_supported = false;
                continue;
            }
            dynamic_index_id     = index_id;
            dynamic_index_offset = index_offset;
            continue;
        }

        if (index_dependence == InvocationDependence::Unknown)
        {
            // Do not infer a fixed index from missing dependence metadata.
            // Continue so a later Varying index is still reflected in the
            // result pointer dependence.
            indexes_supported = false;
            continue;
        }

        // The common helper rejects ranges, arbitrary/uninitialized values,
        // negative signed values, and non-integer scalars. PointerV stores path
        // elements as uint32_t, so also reject values that would be truncated.
        uint64_t fixed_index = 0;
        if (!TryGetFixedNonNegativeIntegerScalar(index_id, fixed_index) ||
            fixed_index > std::numeric_limits<uint32_t>::max())
        {
            indexes_supported = false;
        }
    }

    if (result_path_size < index_ids.size())
    {
        // The completed pointer path must contain every index appended by this
        // AccessChain before an instruction-local operand can be mapped to it.
        indexes_supported = false;
    }

    analysis.index_roles_proven = indexes_supported;
    if (!indexes_supported || dynamic_index_id == 0)
    {
        return analysis;
    }

    // Varying identifies the dynamic candidate; its value range must still be
    // an exact, enumerable dense sequence before it can drive address variants.
    const DenseValueRangeInfo& dynamic_index_range = value_meta_[dynamic_index_id].value_range;
    if (!dynamic_index_range.valid ||
        !dynamic_index_range.thread_dependent ||
        !dynamic_index_range.dense_range ||
        dynamic_index_range.stride == 0 ||
        dynamic_index_range.max < dynamic_index_range.min)
    {
        return analysis;
    }

    const uint64_t index_span = dynamic_index_range.max - dynamic_index_range.min;
    if ((index_span % dynamic_index_range.stride) != 0)
    {
        // The inclusive maximum must be reachable from min by whole stride
        // steps, otherwise min/stride/max do not describe one exact sequence.
        return analysis;
    }

    // DenseValueRangeInfo stores uint64_t values, but PointerV::idx_path stores
    // uint32_t indexes. Reject values that would be truncated when constructing
    // the min and max pointers.
    if (dynamic_index_range.min > std::numeric_limits<uint32_t>::max() ||
        dynamic_index_range.max > std::numeric_limits<uint32_t>::max())
    {
        return analysis;
    }

    // The path can begin with indexes inherited from the base pointer, so map
    // the instruction-local operand to its position in the complete path.
    const size_t appended_path_begin = result_path_size - index_ids.size();
    analysis.dense_selection = DenseAccessChainIndexSelection{
        appended_path_begin + dynamic_index_offset,
        dynamic_index_range,
    };
    return analysis;
}

bool SPIRVSimulator::TryProveDenseAccessChainTypedLayout(
    const PointerV&            result_pointer,
    size_t                     dynamic_index_path_position,
    const DenseValueRangeInfo& dynamic_index_range) const
{
    if (dynamic_index_path_position >= result_pointer.idx_path.size())
    {
        return false;
    }

    // Walk the fixed prefix without ResolvePointerV(). That resolver assumes
    // valid struct member indexes, so typed bounds must be proved first. This
    // walk also identifies the container directly indexed by the dynamic value.
    const Type& base_pointer_type = GetTypeByTypeId(result_pointer.base_type_id);
    if (base_pointer_type.kind != Type::Kind::Pointer)
    {
        return false;
    }

    uint32_t prefix_container_type_id = base_pointer_type.pointer.pointee_type_id;
    PointerV prefix_container_pointer = result_pointer;
    prefix_container_pointer.idx_path.clear();

    for (size_t path_position = 0; path_position < dynamic_index_path_position; ++path_position)
    {
        const uint32_t fixed_index = result_pointer.idx_path[path_position];
        const Type& prefix_container_type = GetTypeByTypeId(prefix_container_type_id);

        if (prefix_container_type.kind == Type::Kind::Struct)
        {
            const auto members_it = struct_members_.find(prefix_container_type_id);
            if (members_it == struct_members_.end() || fixed_index >= members_it->second.size())
            {
                return false;
            }
            prefix_container_type_id = members_it->second[fixed_index];
        }
        else if (prefix_container_type.kind == Type::Kind::Array)
        {
            if (fixed_index >= GetArrayLength(prefix_container_type.array.length_id))
            {
                return false;
            }
            prefix_container_type_id = prefix_container_type.array.elem_type_id;
        }
        else if (prefix_container_type.kind == Type::Kind::RuntimeArray)
        {
            // A fixed runtime-array prefix is one invariant container and is
            // accepted only when its logical length is explicitly known.
            uint64_t runtime_length = 0;
            if (!TryGetRuntimeArrayLength(prefix_container_pointer, runtime_length) ||
                fixed_index >= runtime_length)
            {
                return false;
            }
            prefix_container_type_id = prefix_container_type.array.elem_type_id;
        }
        else if (prefix_container_type.kind == Type::Kind::Vector)
        {
            if (fixed_index >= prefix_container_type.vector.elem_count)
            {
                return false;
            }
            prefix_container_type_id = prefix_container_type.vector.elem_type_id;
        }
        else
        {
            return false;
        }

        prefix_container_pointer.idx_path.push_back(fixed_index);
    }

    const uint32_t dynamic_index_container_type_id = prefix_container_type_id;
    const Type& dynamic_index_container_type = GetTypeByTypeId(dynamic_index_container_type_id);

    // Remove the dynamic index and its fixed suffix. The remaining pointer
    // identifies the one container whose bounds the dynamic range must satisfy.
    PointerV dynamic_index_container_pointer = result_pointer;
    dynamic_index_container_pointer.idx_path.resize(dynamic_index_path_position);

    bool     runtime_bounds_deferred_to_backing = false;
    uint32_t suffix_container_type_id           = 0;

    // A dynamic first path element in these logical storage classes is a
    // descriptor-array selection. It may switch allocations and therefore
    // cannot be represented by offsets from one resolved backing pointer.
    const bool is_top_level_descriptor_array =
        dynamic_index_path_position == 0 &&
        (result_pointer.storage_class == spv::StorageClass::StorageClassUniform ||
         result_pointer.storage_class == spv::StorageClass::StorageClassUniformConstant ||
         result_pointer.storage_class == spv::StorageClass::StorageClassStorageBuffer);

    if (dynamic_index_container_type.kind == Type::Kind::Vector)
    {
        if (dynamic_index_range.max >= dynamic_index_container_type.vector.elem_count)
        {
            return false;
        }
        suffix_container_type_id = dynamic_index_container_type.vector.elem_type_id;
    }
    else if (dynamic_index_container_type.kind == Type::Kind::Array)
    {
        if (is_top_level_descriptor_array ||
            dynamic_index_range.max >= GetArrayLength(dynamic_index_container_type.array.length_id))
        {
            return false;
        }
        suffix_container_type_id = dynamic_index_container_type.array.elem_type_id;
    }
    else if (dynamic_index_container_type.kind == Type::Kind::RuntimeArray)
    {
        if (is_top_level_descriptor_array)
        {
            return false;
        }

        uint64_t runtime_length = 0;
        if (TryGetRuntimeArrayLength(dynamic_index_container_pointer, runtime_length))
        {
            // This container precedes the varying selection, so one trusted
            // length proves the complete dynamic range in bounds.
            if (dynamic_index_range.max >= runtime_length)
            {
                return false;
            }
        }
        else
        {
            // Only a physical runtime array can defer its missing logical upper
            // bound to the restricted last-Block-member allocation proof below.
            if (result_pointer.storage_class != spv::StorageClass::StorageClassPhysicalStorageBuffer)
            {
                return false;
            }
            runtime_bounds_deferred_to_backing = true;
        }
        suffix_container_type_id = dynamic_index_container_type.array.elem_type_id;
    }
    else
    {
        return false;
    }

    // Validate every fixed suffix before resolving addresses. RuntimeArray is
    // intentionally unsupported here: after the varying index it could denote
    // a different container, and one representative length would not prove the
    // suffix index in bounds for every selected outer element.
    for (size_t path_position = dynamic_index_path_position + 1;
         path_position < result_pointer.idx_path.size();
         ++path_position)
    {
        const uint32_t fixed_index = result_pointer.idx_path[path_position];
        const Type& suffix_container_type = GetTypeByTypeId(suffix_container_type_id);

        if (suffix_container_type.kind == Type::Kind::Struct)
        {
            const auto members_it = struct_members_.find(suffix_container_type_id);
            if (members_it == struct_members_.end() || fixed_index >= members_it->second.size())
            {
                return false;
            }
            suffix_container_type_id = members_it->second[fixed_index];
        }
        else if (suffix_container_type.kind == Type::Kind::Array)
        {
            if (fixed_index >= GetArrayLength(suffix_container_type.array.length_id))
            {
                return false;
            }
            suffix_container_type_id = suffix_container_type.array.elem_type_id;
        }
        else if (suffix_container_type.kind == Type::Kind::Vector)
        {
            if (fixed_index >= suffix_container_type.vector.elem_count)
            {
                return false;
            }
            suffix_container_type_id = suffix_container_type.vector.elem_type_id;
        }
        else
        {
            return false;
        }
    }

    if (runtime_bounds_deferred_to_backing)
    {
        // An empty path means the dynamic index directly indexes the base
        // runtime array, so there is no parent member whose layout can justify
        // replacing the missing logical length with backing bytes.
        if (dynamic_index_container_pointer.idx_path.empty())
        {
            return false;
        }

        // Backing bytes may replace a missing runtime length only when the
        // runtime array is the final member of a Block. Otherwise bytes after
        // it could belong to another logical member or object.
        PointerV runtime_array_parent_pointer = dynamic_index_container_pointer;
        const uint32_t runtime_array_member_index = runtime_array_parent_pointer.idx_path.back();
        runtime_array_parent_pointer.idx_path.pop_back();

        const uint32_t parent_type_id = GetTargetPointerType(runtime_array_parent_pointer);
        const Type&    parent_type    = GetTypeByTypeId(parent_type_id);
        const auto     members_it     = struct_members_.find(parent_type_id);

        if (parent_type.kind != Type::Kind::Struct ||
            !HasDecorator(parent_type_id, spv::Decoration::DecorationBlock) ||
            members_it == struct_members_.end() ||
            runtime_array_member_index >= members_it->second.size() ||
            runtime_array_member_index != members_it->second.size() - 1 ||
            members_it->second[runtime_array_member_index] != dynamic_index_container_type_id)
        {
            return false;
        }
    }

    return true;
}

bool SPIRVSimulator::TryBuildDenseAccessChainAddressRange(
    const PointerV&               result_pointer,
    uint32_t                      result_pointee_type_id,
    size_t                        dynamic_index_path_position,
    const DenseValueRangeInfo&    dynamic_index_range,
    DenseAccessChainAddressRange& out_range) const
{
    if (dynamic_index_path_position >= result_pointer.idx_path.size() ||
        dynamic_index_range.stride == 0 ||
        dynamic_index_range.max < dynamic_index_range.min ||
        dynamic_index_range.min > std::numeric_limits<uint32_t>::max() ||
        dynamic_index_range.max > std::numeric_limits<uint32_t>::max())
    {
        return false;
    }

    const uint64_t index_span = dynamic_index_range.max - dynamic_index_range.min;
    if ((index_span % dynamic_index_range.stride) != 0)
    {
        return false;
    }

    // Determine the bytes touched by one final leaf access. Numeric vectors are
    // treated as whole elements; container padding belongs to the address
    // stride, not to the accessed element size.
    const Type& result_pointee_type = GetTypeByTypeId(result_pointee_type_id);
    uint64_t    element_size        = 0;
    if (result_pointee_type.kind == Type::Kind::Int ||
        result_pointee_type.kind == Type::Kind::Float ||
        result_pointee_type.kind == Type::Kind::Pointer)
    {
        const size_t bit_size = GetBitsizeOfType(result_pointee_type_id);
        if (bit_size == 0 || (bit_size % 8) != 0)
        {
            // Zero is not a usable layout size, and integer division must not
            // truncate a non-byte-addressable scalar or pointer width.
            return false;
        }
        element_size = static_cast<uint64_t>(bit_size / 8);
    }
    else if (result_pointee_type.kind == Type::Kind::Vector)
    {
        const uint32_t component_type_id = result_pointee_type.vector.elem_type_id;
        const Type&    component_type    = GetTypeByTypeId(component_type_id);
        if (component_type.kind != Type::Kind::Int &&
            component_type.kind != Type::Kind::Float)
        {
            return false;
        }

        const size_t component_bit_size = GetBitsizeOfType(component_type_id);
        if (component_bit_size == 0 || (component_bit_size % 8) != 0)
        {
            // Avoid silently truncating a non-byte-addressable component size
            // through integer division by eight.
            return false;
        }

        const size_t vector_bit_size = GetBitsizeOfType(result_pointee_type_id);
        if (vector_bit_size == 0 || (vector_bit_size % 8) != 0)
        {
            // Check the whole vector independently because this is the byte
            // extent consumed by downstream load/store range handling.
            return false;
        }
        element_size = static_cast<uint64_t>(vector_bit_size / 8);
    }
    else
    {
        return false;
    }

    // Resolve the first and last reachable indexes while preserving all fixed
    // prefix/suffix indexes. Both must resolve relative to the same backing base.
    PointerV min_pointer = result_pointer;
    PointerV max_pointer = result_pointer;
    min_pointer.idx_path[dynamic_index_path_position] = static_cast<uint32_t>(dynamic_index_range.min);
    max_pointer.idx_path[dynamic_index_path_position] = static_cast<uint32_t>(dynamic_index_range.max);

    const std::pair<std::byte*, uint64_t> min_resolved = ResolvePointerV(min_pointer);
    const std::pair<std::byte*, uint64_t> max_resolved = ResolvePointerV(max_pointer);
    if (min_resolved.first == nullptr ||
        max_resolved.first == nullptr ||
        min_resolved.first != max_resolved.first)
    {
        return false;
    }

    const uint64_t base_address = bit_cast<uint64_t>(min_resolved.first);
    uint64_t       min_address  = 0;
    uint64_t       max_address  = 0;
    if (!CheckedAddU64(base_address, min_resolved.second, min_address) ||
        !CheckedAddU64(base_address, max_resolved.second, max_address) ||
        max_address < min_address)
    {
        return false;
    }

    uint64_t byte_stride = element_size;

    // For a multi-element sequence, the next reachable index reveals the
    // actual byte stride, including ArrayStride and struct field layout.
    if (index_span != 0)
    {
        const uint64_t next_index = dynamic_index_range.min + dynamic_index_range.stride;
        PointerV       next_pointer = result_pointer;
        next_pointer.idx_path[dynamic_index_path_position] = static_cast<uint32_t>(next_index);

        const std::pair<std::byte*, uint64_t> next_resolved = ResolvePointerV(next_pointer);
        if (next_resolved.first == nullptr || next_resolved.first != min_resolved.first)
        {
            return false;
        }

        uint64_t next_address = 0;
        if (!CheckedAddU64(base_address, next_resolved.second, next_address) ||
            next_address <= min_address)
        {
            return false;
        }

        byte_stride = next_address - min_address;
        if (byte_stride < element_size)
        {
            // Publishing overlapping elements as independent range members
            // would make downstream read/write classification unsound.
            return false;
        }

        // Prove that the resolved endpoints and derived byte stride form one
        // exact affine sequence; checked arithmetic prevents wraparound.
        const uint64_t step_count = index_span / dynamic_index_range.stride;
        uint64_t       address_span = 0;
        uint64_t       expected_max_address = 0;
        if (!CheckedMulU64(byte_stride, step_count, address_span) ||
            !CheckedAddU64(min_address, address_span, expected_max_address) ||
            expected_max_address != max_address)
        {
            return false;
        }
    }

    uint64_t range_end = 0;
    if (!CheckedAddU64(max_address, element_size, range_end))
    {
        return false;
    }

    out_range = DenseAccessChainAddressRange{
        min_address,
        max_address,
        byte_stride,
        element_size,
    };
    return true;
}

bool SPIRVSimulator::HasUniquePhysicalAddressBacking(uint64_t min_address,
                                                     uint64_t max_address,
                                                     uint64_t element_size) const
{
    if (simulation_data_ == nullptr || element_size == 0 || max_address < min_address)
    {
        return false;
    }

    // The complete address range, including the final element extent, must be
    // covered by exactly one physical allocation. Multiple matches make the
    // backing allocation identity ambiguous.
    size_t matching_allocation_count = 0;
    for (const auto& entry : simulation_data_->physical_address_buffers)
    {
        const size_t allocation_size_value = entry.second.first;
        const std::byte* allocation_data = static_cast<const std::byte*>(entry.second.second);
        if (allocation_data == nullptr || allocation_size_value == 0)
        {
            continue;
        }

        const uint64_t allocation_start = bit_cast<uint64_t>(allocation_data);
        const uint64_t allocation_size  = static_cast<uint64_t>(allocation_size_value);
        if (min_address < allocation_start || min_address - allocation_start >= allocation_size)
        {
            continue;
        }

        const uint64_t max_offset = max_address - allocation_start;
        if (max_offset >= allocation_size || element_size > allocation_size - max_offset)
        {
            continue;
        }

        ++matching_allocation_count;
        if (matching_allocation_count > 1)
        {
            // Overlapping host ranges make allocation identity ambiguous.
            return false;
        }
    }

    return matching_allocation_count == 1;
}

std::optional<CanonicalInvocationSequence>
SPIRVSimulator::TryCollapseToCanonicalInvocationSequence(
    const DenseValueRangeInfo&       range,
    const ComputeDispatchDimensions& num_workgroups,
    const ComputeLocalSize&          local_size)
{
    // Step 1: Require one exact dense numeric range, an exact invocation-affine
    // expression, and a non-empty rectangular compute dispatch domain.
    const InvocationLinearizationInfo& affine = range.invocation_linearization;

    uint64_t exact_range_count = 0;
    if (!affine.valid || !TryGetExactRangeCount(range, exact_range_count) ||
        !local_size.valid || local_size.x == 0 || local_size.y == 0 || local_size.z == 0 ||
        num_workgroups.x == 0 || num_workgroups.y == 0 || num_workgroups.z == 0)
    {
        return std::nullopt;
    }

    const uint64_t nx = num_workgroups.x;
    const uint64_t ny = num_workgroups.y;
    const uint64_t nz = num_workgroups.z;
    const uint64_t lx = local_size.x;
    const uint64_t ly = local_size.y;
    const uint64_t lz = local_size.z;

    // Step 2: Compute the global extents and total invocation count with exact
    // arithmetic. Saturation would make the following proof unsound.
    uint64_t gx = 0;
    uint64_t gy = 0;
    uint64_t gz = 0;
    uint64_t gxy = 0;
    uint64_t invocation_count = 0;
    if (!CheckedMulU64(nx, lx, gx) ||
        !CheckedMulU64(ny, ly, gy) ||
        !CheckedMulU64(nz, lz, gz) ||
        !CheckedMulU64(gx, gy, gxy) ||
        !CheckedMulU64(gxy, gz, invocation_count) ||
        invocation_count == 0)
    {
        return std::nullopt;
    }

    struct CanonicalAxisConstraint
    {
        uint64_t extent            = 1;
        uint64_t ordinal_weight    = 0;
        int64_t  value_coefficient = 0;
    };

    // Step 3: Associate each workgroup/local coordinate with its extent, its
    // canonical x-fastest ordinal weight, and the affine value coefficient.
    uint64_t workgroup_y_weight = 0;
    uint64_t workgroup_z_weight = 0;
    if (!CheckedMulU64(gx, ly, workgroup_y_weight) || !CheckedMulU64(gxy, lz, workgroup_z_weight))
    {
        return std::nullopt;
    }

    const std::array<CanonicalAxisConstraint, 6> axes = {{
        { lx, 1, affine.local_coefficients[0] },
        { nx, lx, affine.workgroup_coefficients[0] },
        { ly, gx, affine.local_coefficients[1] },
        { ny, workgroup_y_weight, affine.workgroup_coefficients[1] },
        { lz, gxy, affine.local_coefficients[2] },
        { nz, workgroup_z_weight, affine.workgroup_coefficients[2] },
    }};

    // Step 4: Derive the candidate value step from the first coordinate that
    // actually varies in this dispatch. A one-invocation domain has no
    // observable adjacent step and therefore uses zero.
    int64_t signed_step = 0;
    if (invocation_count > 1)
    {
        const CanonicalAxisConstraint* candidate_axis = nullptr;
        for (const CanonicalAxisConstraint& axis : axes)
        {
            if (axis.extent > 1)
            {
                candidate_axis = &axis;
                break;
            }
        }

        if (candidate_axis == nullptr || !CheckedExactDivideI64ByU64(candidate_axis->value_coefficient,
                                                                     candidate_axis->ordinal_weight,
                                                                     signed_step))
        {
            return std::nullopt;
        }
    }

    // Step 5: Every varying coordinate must have exactly the coefficient
    // implied by the same canonical signed step and its ordinal weight.
    for (const CanonicalAxisConstraint& axis : axes)
    {
        if (axis.extent == 1)
        {
            continue;
        }

        int64_t expected_coefficient = 0;
        if (!CheckedMulI64ByU64(signed_step, axis.ordinal_weight, expected_coefficient) ||
            expected_coefficient != axis.value_coefficient)
        {
            return std::nullopt;
        }
    }

    // Step 6: Compute the canonical first and last values, then require their
    // envelope to describe the same endpoints as the numeric range proof.
    const int64_t first       = affine.value_at_dispatch_origin;
    int64_t       value_delta = 0;
    int64_t       last        = 0;
    if (!CheckedMulI64ByU64(signed_step, invocation_count - 1, value_delta) ||
        !CheckedAddI64(first, value_delta, last) ||
        first < 0 || last < 0)
    {
        return std::nullopt;
    }

    const uint64_t first_u64    = static_cast<uint64_t>(first);
    const uint64_t last_u64     = static_cast<uint64_t>(last);
    const uint64_t sequence_min = std::min(first_u64, last_u64);
    const uint64_t sequence_max = std::max(first_u64, last_u64);
    if (sequence_min != range.min || sequence_max != range.max)
    {
        return std::nullopt;
    }

    // Step 7: Cross-check numeric cardinality and stride before publishing the
    // sequence. A singleton domain is one-to-one; a constant sequence over
    // multiple invocations is valid but cannot address distinct slots.
    if (invocation_count == 1)
    {
        if (exact_range_count != 1)
        {
            return std::nullopt;
        }
        return CanonicalInvocationSequence{ first, 0, 1, true };
    }

    if (signed_step == 0)
    {
        if (exact_range_count != 1 || range.min != range.max)
        {
            return std::nullopt;
        }
        return CanonicalInvocationSequence{ first, 0, invocation_count, false };
    }

    if (MagnitudeI64(signed_step) != range.stride || exact_range_count != invocation_count)
    {
        return std::nullopt;
    }

    return CanonicalInvocationSequence{ first, signed_step, invocation_count, true };
}

bool SPIRVSimulator::TrySetCanonicalStridedElementSpan(uint32_t result_id, const CanonicalInvocationSequence& sequence)
{
    ValueMetadata& result_meta = value_meta_[result_id];

    if (!result_meta.address_range_valid || result_meta.strided_element_span.valid ||
        !sequence.one_to_one || sequence.count == 0 ||
        (sequence.count > 1 && sequence.signed_step == 0))
    {
        return false;
    }

    uint64_t first_address = result_meta.address_range_min;
    int64_t  signed_byte_stride = 0;
    if (sequence.count > 1)
    {
        if (result_meta.address_range_stride > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
        {
            return false;
        }

        const int64_t byte_stride = static_cast<int64_t>(result_meta.address_range_stride);
        if (sequence.signed_step > 0)
        {
            signed_byte_stride = byte_stride;
        }
        else
        {
            first_address      = result_meta.address_range_max;
            signed_byte_stride = -byte_stride;
        }
    }

    StridedElementSpan candidate;
    candidate.first_address = first_address;
    candidate.byte_stride   = signed_byte_stride;
    candidate.count         = sequence.count;
    candidate.element_size  = result_meta.address_element_size;
    candidate.valid         = true;

    // Complete the span proof with the same signed-offset arithmetic used by downstream consumers.
    // The address-range proof uses uint64_t arithmetic, so a valid range can still have a total byte offset
    // that is not representable by TryGetSpanElementAddress().
    uint64_t last_address = 0;
    if (!TryGetSpanElementAddress(candidate, candidate.count - 1, last_address))
    {
        return false;
    }

    const uint64_t expected_last_address = candidate.byte_stride < 0 ? result_meta.address_range_min : result_meta.address_range_max;
    if (last_address != expected_last_address)
    {
        return false;
    }

    result_meta.strided_element_span = candidate;
    return true;
}

bool SPIRVSimulator::TryCreateLazyElementwiseSource(uint32_t result_id, const StridedElementSpan& slots)
{
    if (!slots.valid)
    {
        return false;
    }

    // Each dynamic external load owns a distinct temporal state, even when
    // another load happens to use the same source slots. Geometry and mutable
    // CoW state are published as one indivisible relation.
    std::shared_ptr<ElementwiseSourceState> source = std::make_shared<ElementwiseSourceState>(slots);

    active_elementwise_sources_.push_back(source);

    // Keep the new weak entry alive while opportunistic compaction scans the
    // registry, then publish the complete relation atomically.
    MaybeCompactElementwiseSourceRegistry();
    value_meta_[result_id].elementwise_relation.source = std::move(source);
    return true;
}

void SPIRVSimulator::RecomputeElementwiseSourceCompactionThreshold()
{
    constexpr size_t kMinimumCompactionSize = 64;

    const size_t live_count = active_elementwise_sources_.size();
    if (live_count > std::numeric_limits<size_t>::max() / 2)
    {
        next_elementwise_source_compaction_size_ = std::numeric_limits<size_t>::max();
    }
    else
    {
        next_elementwise_source_compaction_size_ = std::max(kMinimumCompactionSize, live_count * 2);
    }
}

void SPIRVSimulator::MaybeCompactElementwiseSourceRegistry()
{
    // Avoid an O(registry size) scan for every external load.
    if (active_elementwise_sources_.size() < next_elementwise_source_compaction_size_)
    {
        return;
    }

    // Expired entries have no metadata owner. Unavailable relations no longer
    // need write watching; lazy and packed states remain active.
    std::erase_if(active_elementwise_sources_,
                  [](const std::weak_ptr<ElementwiseSourceState>& entry)
                  {
                      const std::shared_ptr<ElementwiseSourceState> source = entry.lock();
                      return !source || source->kind == ElementwiseSourceStorageKind::Unavailable;
                  });

    // Space complete scans geometrically when most registered sources remain
    // live, while stale-heavy loops return to the minimum trigger.
    RecomputeElementwiseSourceCompactionThreshold();
}

bool SPIRVSimulator::TryGetExternalWriteSpan(uint32_t pointer_id, StridedElementSpan& out_span) const
{
    out_span = {};
    const ValueMetadata& metadata = value_meta_[pointer_id];
    if (metadata.strided_element_span.valid)
    {
        out_span = metadata.strided_element_span;
        return true;
    }

    if (!metadata.address_range_valid || metadata.address_range_stride == 0 ||
        metadata.address_range_stride > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        metadata.address_element_size == 0 ||
        metadata.address_range_stride < metadata.address_element_size ||
        metadata.address_range_max < metadata.address_range_min)
    {
        return false;
    }

    const uint64_t address_span = metadata.address_range_max - metadata.address_range_min;
    if ((address_span % metadata.address_range_stride) != 0)
    {
        return false;
    }

    out_span.valid = true;
    out_span.first_address = metadata.address_range_min;
    out_span.byte_stride = static_cast<int64_t>(metadata.address_range_stride);
    out_span.count = (address_span / metadata.address_range_stride) + 1;
    out_span.element_size = metadata.address_element_size;
    return true;
}

ExternalWriteFootprint SPIRVSimulator::BuildExternalWriteFootprint(uint32_t pointer_id, const PointerV& pointer) const
{
    ExternalWriteFootprint footprint;

    StridedElementSpan span;
    if (TryGetExternalWriteSpan(pointer_id, span))
    {
        footprint.kind = ExternalWriteFootprint::Kind::ExactSpan;
        footprint.span = span;
        return footprint;
    }

    const std::pair<std::byte*, uint64_t> resolved_pointer = ResolvePointerV(pointer);
    if (resolved_pointer.first == nullptr)
    {
        // WritePointer treats a missing optional external backing as a no-op.
        return footprint;
    }

    const Type& target_type = GetTypeByTypeId(GetTargetPointerType(pointer));
    if (target_type.kind != Type::Kind::BoolT &&
        target_type.kind != Type::Kind::Int &&
        target_type.kind != Type::Kind::Float &&
        target_type.kind != Type::Kind::Pointer &&
        target_type.kind != Type::Kind::Vector)
    {
        // Aggregate layout can contain padding that GetBitsizeOfType does not
        // describe as one conservative concrete write interval.
        return footprint;
    }

    const size_t target_bit_size = GetBitsizeOfTargetType(pointer);
    const uint64_t concrete_size = static_cast<uint64_t>(target_bit_size / 8);
    uint64_t       concrete_address = 0;
    if (!CheckedAddU64(bit_cast<uint64_t>(resolved_pointer.first), resolved_pointer.second, concrete_address))
    {
        return footprint;
    }

    uint64_t concrete_end = 0;
    if (!CheckedAddU64(concrete_address, concrete_size, concrete_end))
    {
        return footprint;
    }

    footprint.kind = ExternalWriteFootprint::Kind::ExactSpan;
    footprint.span.valid = true;
    footprint.span.first_address = concrete_address;
    footprint.span.byte_stride = 0;
    footprint.span.count = 1;
    footprint.span.element_size = concrete_size;
    return footprint;
}

bool SPIRVSimulator::ActualElementBytesOverlap(const StridedElementSpan& lhs, const StridedElementSpan& rhs)
{
    // Normalize either stride direction to the half-open envelope
    // [minimum element start, maximum element end).
    auto get_envelope = [](const StridedElementSpan& span,
                           uint64_t& minimum_start,
                           uint64_t& envelope_end) {
        uint64_t last_start = 0;
        (void)TryGetSpanElementAddress(span, span.count - 1, last_start);
        minimum_start = std::min(span.first_address, last_start);
        envelope_end = std::max(span.first_address, last_start) + span.element_size;
    };

    uint64_t lhs_min = 0;
    uint64_t lhs_max = 0;
    const uint64_t lhs_step = MagnitudeI64(lhs.byte_stride);
    get_envelope(lhs, lhs_min, lhs_max);

    uint64_t rhs_min = 0;
    uint64_t rhs_max = 0;
    const uint64_t rhs_step = MagnitudeI64(rhs.byte_stride);
    get_envelope(rhs, rhs_min, rhs_max);

    // Disjoint envelopes prove that no concrete element pair can overlap.
    if (lhs_max <= rhs_min || rhs_max <= lhs_min)
    {
        return false;
    }

    // Find the first sequence element whose end lies after the singleton start.
    // Envelope overlap guarantees that this candidate is in range.
    auto singleton_overlaps_sequence = [](uint64_t singleton_min,
                                          uint64_t singleton_max,
                                          uint64_t sequence_min,
                                          uint64_t sequence_step,
                                          uint64_t sequence_element_size) {
        const uint64_t first_element_end = sequence_min + sequence_element_size;

        uint64_t candidate_index = 0;
        if (first_element_end <= singleton_min)
        {
            const uint64_t gap = singleton_min - first_element_end;
            candidate_index = gap / sequence_step + 1;
        }

        const uint64_t candidate_start = sequence_min + candidate_index * sequence_step;
        return singleton_max > candidate_start;
    };

    // Two singleton envelopes that reach here overlap directly.
    if (lhs.count == 1 && rhs.count == 1)
    {
        return true;
    }

    // A singleton needs only one arithmetic lookup in the other sequence.
    if (lhs.count == 1)
    {
        return singleton_overlaps_sequence(lhs_min, lhs_max, rhs_min, rhs_step, rhs.element_size);
    }

    if (rhs.count == 1)
    {
        return singleton_overlaps_sequence(rhs_min, rhs_max, lhs_min, lhs_step, lhs.element_size);
    }

    // With equal stride magnitudes, translate any overlapping element pair
    // towards the earlier sequence start. The later start then overlaps some
    // element of the earlier sequence exactly when the two sequences overlap.
    // This also covers unequal element sizes and sizes on either side of the
    // stride magnitude.
    if (lhs_step == rhs_step)
    {
        if (lhs_min <= rhs_min)
        {
            const uint64_t rhs_first_end = rhs_min + rhs.element_size;
            return singleton_overlaps_sequence(rhs_min, rhs_first_end, lhs_min, lhs_step, lhs.element_size);
        }

        const uint64_t lhs_first_end = lhs_min + lhs.element_size;
        return singleton_overlaps_sequence(lhs_min, lhs_first_end, rhs_min, rhs_step, rhs.element_size);
    }

    // For unequal strides, walk the ascending sequences and arithmetically
    // skip every element that must end before the current opposing element.
    uint64_t lhs_index = 0;
    uint64_t rhs_index = 0;
    uint64_t lhs_element_start = lhs_min;
    uint64_t rhs_element_start = rhs_min;

    while (true)
    {
        uint64_t lhs_element_end = 0;
        uint64_t rhs_element_end = 0;
        if (!CheckedAddU64(lhs_element_start, lhs.element_size, lhs_element_end) ||
            !CheckedAddU64(rhs_element_start, rhs.element_size, rhs_element_end))
        {
            return true;
        }

        // Test the current pair as half-open byte intervals.
        if (lhs_element_start < rhs_element_end && rhs_element_start < lhs_element_end)
        {
            return true;
        }

        if (lhs_element_end <= rhs_element_start)
        {
            // Jump to the first lhs element that could cross the current rhs start.
            const uint64_t gap = rhs_element_start - lhs_element_end;
            const uint64_t advance = gap / lhs_step + 1;
            const uint64_t remaining = lhs.count - 1 - lhs_index;
            if (advance > remaining)
            {
                return false;
            }

            uint64_t advance_bytes = 0;
            if (!CheckedMulU64(advance, lhs_step, advance_bytes) ||
                !CheckedAddU64(lhs_element_start, advance_bytes, lhs_element_start))
            {
                return true;
            }
            lhs_index += advance;
        }
        else
        {
            // The intervals are disjoint and lhs did not end first, so jump
            // past rhs elements that must end before the current lhs element.
            const uint64_t gap = lhs_element_start - rhs_element_end;
            const uint64_t advance = gap / rhs_step + 1;
            const uint64_t remaining = rhs.count - 1 - rhs_index;
            if (advance > remaining)
            {
                return false;
            }

            uint64_t advance_bytes = 0;
            if (!CheckedMulU64(advance, rhs_step, advance_bytes) ||
                !CheckedAddU64(rhs_element_start, advance_bytes, rhs_element_start))
            {
                return true;
            }
            rhs_index += advance;
        }
    }
}

void SPIRVSimulator::InvalidateUniformDerivedClasses(const ExternalWriteFootprint& destination)
{
    if (!memory_flag_tracker_)
    {
        return;
    }

    memory_flag_tracker_->invalidateUniformDerivedClassesIf(
        [&destination](uint64_t first_address,
                       int64_t  byte_stride,
                       uint64_t element_count,
                       uint64_t element_size) {
            if (destination.kind == ExternalWriteFootprint::Kind::Unknown)
            {
                return true;
            }

            const StridedElementSpan class_span{
                true,
                first_address,
                byte_stride,
                element_count,
                element_size,
            };
            return ActualElementBytesOverlap(class_span, destination.span);
        });
}

void SPIRVSimulator::InvalidateElementwiseSourceState(ElementwiseSourceState& source)
{
    source.kind = ElementwiseSourceStorageKind::Unavailable;
    std::vector<std::byte>().swap(source.packed_snapshot);
}

bool SPIRVSimulator::MaterializeElementwiseSource(ElementwiseSourceState& source)
{
    const StridedElementSpan& slots = source.slots;

    if (source.kind != ElementwiseSourceStorageKind::LazyHostShadow)
    {
        return false;
    }

    // Pack only the actual element bytes. Padding between strided source slots
    // is intentionally omitted from the snapshot.
    uint64_t packed_size = 0;
    if (!CheckedMulU64(slots.count, slots.element_size, packed_size))
    {
        return false;
    }

    std::vector<std::byte> candidate;
    // Unlike ordinary vector sizes already expressed as size_t, packed_size
    // comes from uint64_t metadata and may exceed the container's limits.
    if (!ResizeChecked(candidate, packed_size))
    {
        return false;
    }

    // Gather into a temporary first. A failure must leave the shared state
    // lazy so that the caller can invalidate it without publishing a partial
    // load-time snapshot to other metadata copies.
    for (uint64_t i = 0; i < slots.count; ++i)
    {
        uint64_t source_address = 0;
        (void)TryGetSpanElementAddress(slots, i, source_address);

        const uint64_t packed_offset = i * slots.element_size;
        std::memcpy(candidate.data() + static_cast<size_t>(packed_offset),
                    bit_cast<const std::byte*>(source_address),
                    static_cast<size_t>(slots.element_size));
    }

    // Publish only after every slot has been gathered. All ElementwiseSource
    // metadata sharing this state then observes the complete snapshot.
    source.packed_snapshot = std::move(candidate);
    if (memory_flag_tracker_)
    {
        for (uint64_t i = 0; i < slots.count; ++i)
        {
            uint64_t source_address = 0;
            (void)TryGetSpanElementAddress(slots, i, source_address);
            memory_flag_tracker_->copy(
                source_address,
                bit_cast<uint64_t>(source.packed_snapshot.data() + i * slots.element_size),
                slots.element_size);
        }
    }
    source.kind = ElementwiseSourceStorageKind::PackedSnapshot;
    return true;
}

void SPIRVSimulator::PrepareElementwiseSourcesBeforeExternalWrite(const ExternalWriteFootprint& write)
{
    // Scan every registered load-time version before any external bytes are
    // changed. Exact same-slot writes require temporal preservation, while a
    // non-exact overlap makes the compressed relation unsafe. Do not return
    // early: other lazy sources may still need snapshots before this write.
    for (auto it = active_elementwise_sources_.begin(); it != active_elementwise_sources_.end(); )
    {
        std::shared_ptr<ElementwiseSourceState> source = it->lock();

        // The registry is non-owning. Remove relations with no metadata owner,
        // and relations already made unavailable by another shared copy.
        if (!source || source->kind == ElementwiseSourceStorageKind::Unavailable)
        {
            it = active_elementwise_sources_.erase(it);
            continue;
        }

        // Unknown write geometry may overlap any active source.
        if (write.kind == ExternalWriteFootprint::Kind::Unknown)
        {
            InvalidateElementwiseSourceState(*source);
            it = active_elementwise_sources_.erase(it);
            continue;
        }

        // A disjoint write cannot change this source's load-time bytes.
        if (!ActualElementBytesOverlap(source->slots, write.span))
        {
            ++it;
            continue;
        }

        // An overlapping write is safe only with the exact same slot mapping.
        if (source->slots != write.span)
        {
            InvalidateElementwiseSourceState(*source);
            it = active_elementwise_sources_.erase(it);
            continue;
        }

        if (source->kind == ElementwiseSourceStorageKind::LazyHostShadow && !MaterializeElementwiseSource(*source))
        {
            // No compressed consumer may use a partially or unsuccessfully
            // preserved load-time value.
            InvalidateElementwiseSourceState(*source);
            it = active_elementwise_sources_.erase(it);
            continue;
        }

        // Keep packed sources registered: a later non-exact overlapping write
        // must still invalidate them rather than consume a race-masking copy.
        ++it;
    }

    // A full scan may have removed many stale or unsafe entries; keep the
    // amortized compaction threshold proportional to the remaining registry.
    RecomputeElementwiseSourceCompactionThreshold();
}

SPIRVSimulator::CompressedOperationResult SPIRVSimulator::TryCompressedElementwiseExternalStore(uint32_t pointer_id, uint32_t object_id)
{
    const StridedElementSpan& destination = value_meta_[pointer_id].strided_element_span;
    const std::shared_ptr<ElementwiseSourceState>& source = value_meta_[object_id].elementwise_relation.source;

    if (!source || !destination.valid)
    {
        return CompressedOperationResult::NotApplicable;
    }
    if (source->kind == ElementwiseSourceStorageKind::Unavailable)
    {
        return CompressedOperationResult::Incomplete;
    }
    if (destination.count != source->slots.count ||
        destination.element_size != source->slots.element_size)
    {
        return CompressedOperationResult::Incomplete;
    }

    const bool exact_same_slot_mapping = source->slots == destination;
    if (!exact_same_slot_mapping && ActualElementBytesOverlap(source->slots, destination))
    {
        return CompressedOperationResult::Incomplete;
    }

    uint64_t packed_size = 0;
    if (!CheckedMulU64(destination.count, destination.element_size, packed_size))
    {
        return CompressedOperationResult::Incomplete;
    }

    std::vector<std::byte> gathered_source;
    const std::byte*       packed_source = nullptr;
    if (source->kind == ElementwiseSourceStorageKind::PackedSnapshot)
    {
        if (source->packed_snapshot.size() != packed_size)
        {
            return CompressedOperationResult::Incomplete;
        }
        packed_source = source->packed_snapshot.data();
    }
    else
    {
        if (source->kind != ElementwiseSourceStorageKind::LazyHostShadow)
        {
            return CompressedOperationResult::Incomplete;
        }

        // packed_size comes from uint64_t metadata arithmetic rather than a
        // container size, so validate its representability before resize().
        if (!ResizeChecked(gathered_source, packed_size))
        {
            return CompressedOperationResult::Incomplete;
        }

        // Gather the complete source sequence before scattering. This both
        // preserves canonical invocation order and prevents host-copy
        // self-clobber if future eligibility rules admit more alias patterns.
        for (uint64_t i = 0; i < source->slots.count; ++i)
        {
            uint64_t source_address = 0;
            (void)TryGetSpanElementAddress(source->slots, i, source_address);

            const uint64_t packed_offset = i * source->slots.element_size;
            std::memcpy(gathered_source.data() + static_cast<size_t>(packed_offset),
                        bit_cast<const std::byte*>(source_address),
                        static_cast<size_t>(source->slots.element_size));
        }
        packed_source = gathered_source.data();
    }

    for (uint64_t i = 0; i < destination.count; ++i)
    {
        uint64_t destination_address = 0;
        (void)TryGetSpanElementAddress(destination, i, destination_address);

        const uint64_t packed_offset = i * destination.element_size;
        std::memcpy(bit_cast<std::byte*>(destination_address),
                    packed_source + static_cast<size_t>(packed_offset),
                    static_cast<size_t>(destination.element_size));
    }

    // Publish the same complete copy relation as the byte writeback. Snapshot
    // mappings retain the load-time lineage even after the source is overwritten.
    if (memory_flag_tracker_)
    {
        for (uint64_t i = 0; i < destination.count; ++i)
        {
            uint64_t source_address      = 0;
            uint64_t destination_address = 0;
            (void)TryGetSpanElementAddress(destination, i, destination_address);
            if (source->kind == ElementwiseSourceStorageKind::PackedSnapshot)
            {
                source_address = bit_cast<uint64_t>(
                    source->packed_snapshot.data() + i * destination.element_size);
            }
            else
            {
                (void)TryGetSpanElementAddress(source->slots, i, source_address);
            }
            memory_flag_tracker_->copy(source_address, destination_address, destination.element_size);
            memory_flag_tracker_->markLineage(
                destination_address,
                destination.element_size,
                value_meta_[object_id].flags);
        }
    }

    if (!exact_same_slot_mapping)
    {
        simulation_results_->elementwise_writebacks.push_back({ source->slots, destination, source->kind });
    }

    return CompressedOperationResult::Complete;
}

SPIRVSimulator::CompressedOperationResult SPIRVSimulator::TryCompressedFixedValueExternalStore(
    uint32_t pointer_id,
    uint32_t object_id)
{
    StridedElementSpan destination;
    const ValueMetadata& object_meta = value_meta_[object_id];

    // Fixed-value broadcast needs complete slot coverage, but unlike an
    // elementwise copy it does not require canonical invocation ordering.
    if (!TryGetExternalWriteSpan(pointer_id, destination) ||
        object_meta.invocation_dependence != InvocationDependence::Invariant)
    {
        return CompressedOperationResult::NotApplicable;
    }

    // Once the fixed relation and destination mapping are both present, any
    // unsupported or inconsistent state requires the ordinary full-dispatch
    // fallback rather than a representative-only broadcast.
    if ((object_meta.flags & (SPS_FLAG_IS_ARBITRARY | SPS_FLAG_UNINITIALIZED)) != 0)
    {
        return CompressedOperationResult::Incomplete;
    }

    const uint32_t object_type_id = GetTypeID(object_id);
    const Type&    object_type    = GetTypeByTypeId(object_type_id);

    bool supported_type = object_type.kind == Type::Kind::Int ||
                          object_type.kind == Type::Kind::Float;
    if (object_type.kind == Type::Kind::Vector)
    {
        const Type& component_type = GetTypeByTypeId(object_type.vector.elem_type_id);
        supported_type = component_type.kind == Type::Kind::Int ||
                         component_type.kind == Type::Kind::Float;
    }
    if (!supported_type)
    {
        return CompressedOperationResult::Incomplete;
    }

    std::vector<std::byte> packed_value;
    if (!ResizeChecked(packed_value, destination.element_size))
    {
        return CompressedOperationResult::Incomplete;
    }
    WriteValue(packed_value.data(), object_type_id, GetValue(object_id));

    for (uint64_t i = 0; i < destination.count; ++i)
    {
        uint64_t destination_address = 0;
        (void)TryGetSpanElementAddress(destination, i, destination_address);

        std::memcpy(bit_cast<std::byte*>(destination_address),
                    packed_value.data(),
                    static_cast<size_t>(destination.element_size));
    }

    return CompressedOperationResult::Complete;
}

SPIRVSimulator::CompressedOperationResult SPIRVSimulator::TryPublishElementwisePhysicalAddressResult(
    uint32_t operand_id,
    uint64_t expected_element_size)
{
    const ValueMetadata& operand_meta = value_meta_[operand_id];
    const ElementwiseRelationMetadata& relation = operand_meta.elementwise_relation;
    const std::shared_ptr<ElementwiseSourceState>& source = relation.source;

    if (!source)
    {
        // No complete source exists for this operand. The caller separately
        // decides whether other metadata still proves incomplete coverage.
        return CompressedOperationResult::NotApplicable;
    }

    // Publishing the complete invocation-ordered pointer values depends only
    // on the elementwise source. A class view is optional persistent metadata
    // and is promoted independently below.
    if (expected_element_size == 0 || !source->slots.valid ||
        source->kind == ElementwiseSourceStorageKind::Unavailable ||
        source->slots.element_size != expected_element_size)
    {
        return CompressedOperationResult::Incomplete;
    }

    PhysicalAddressData physical_address_data;
    physical_address_data.raw_pointer_value = 0;
    physical_address_data.physical_address_range.emplace();
    const MemoryFlagTracker::UniformDerivedClassView& view = relation.uniform_derived_class_view;
    if (view.valid() &&
        source->slots.count == view.elementCount() &&
        source->slots.element_size == view.elementSize())
    {
        physical_address_data.physical_address_range->class_id = view.classId();
    }
    physical_address_data.physical_address_range->elementwise_source = source;
    simulation_results_->physical_address_data.push_back(std::move(physical_address_data));
    return CompressedOperationResult::Complete;
}

SPIRVSimulator::CompressedOperationResult SPIRVSimulator::MaybePromoteUniformDerivedPointerView(
    uint32_t operand_id,
    uint64_t expected_element_size)
{
    const ElementwiseRelationMetadata& relation = value_meta_[operand_id].elementwise_relation;
    const MemoryFlagTracker::UniformDerivedClassView& view = relation.uniform_derived_class_view;

    if (!view.valid())
    {
        return CompressedOperationResult::NotApplicable;
    }

    // Promotion is a persistent class operation. It depends on the view's
    // pointer-width geometry, not on whether an elementwise source can be
    // published for this particular result.
    if (expected_element_size == 0 || view.elementSize() != expected_element_size)
    {
        return CompressedOperationResult::Incomplete;
    }

    if (!memory_flag_tracker_ ||
        !memory_flag_tracker_->promoteUniformDerivedClassView(view, SPS_FLAG_IS_PBUFFER_PTR))
    {
        return CompressedOperationResult::Incomplete;
    }

    return CompressedOperationResult::Complete;
}

bool SPIRVSimulator::HasKnownMultiInvocationCoverage(const ValueMetadata& metadata) const
{
    const std::shared_ptr<ElementwiseSourceState>& source = metadata.elementwise_relation.source;

    if (source && (!source->slots.valid || source->slots.count > 1))
    {
        return true;
    }

    if (metadata.strided_element_span.valid && metadata.strided_element_span.count > 1)
    {
        return true;
    }

    if (metadata.invocation_dependence == InvocationDependence::Varying)
    {
        return true;
    }

    // Preserve the legacy thread-specific signal only when tri-state metadata
    // has no stronger conclusion. An Invariant proof must not be overridden by
    // a conservatively accumulated legacy flag.
    return metadata.invocation_dependence == InvocationDependence::Unknown &&
           (metadata.flags & SPS_FLAG_THREAD_SPECIFIC) != 0;
}

void SPIRVSimulator::HandleElementwisePhysicalAddressResult(uint32_t operand_id, uint64_t expected_element_size)
{
    const CompressedOperationResult publish_result =
        TryPublishElementwisePhysicalAddressResult(operand_id, expected_element_size);
    const CompressedOperationResult promotion_result =
        MaybePromoteUniformDerivedPointerView(operand_id, expected_element_size);

    if (publish_result == CompressedOperationResult::Incomplete ||
        (publish_result == CompressedOperationResult::NotApplicable &&
         HasKnownMultiInvocationCoverage(value_meta_[operand_id])) ||
        promotion_result == CompressedOperationResult::Incomplete)
    {
        simulation_results_->read_side_pointer_coverage_incomplete = true;
    }
}

bool SPIRVSimulator::TrySetDenseAccessChainAddressRange(
    const Instruction&              instruction,
    const PointerV&                 result_pointer,
    DenseAccessChainIndexSelection* out_dynamic_index_selection)
{
    assert(instruction.opcode == spv::Op::OpAccessChain ||
           instruction.opcode == spv::Op::OpInBoundsAccessChain);

    const uint32_t result_type_id = instruction.words[1];
    const uint32_t result_id      = instruction.words[2];
    const uint32_t base_id        = instruction.words[3];
    const Type&    result_type    = GetTypeByTypeId(result_type_id);

    // Address-range construction is best-effort. Clear every address field up front
    // so any rejection below leaves no partially usable range.
    ValueMetadata& out_meta = value_meta_[result_id];
    out_meta.invocation_dependence = InvocationDependence::Unknown;
    out_meta.address_range_valid   = false;
    out_meta.address_range_min     = 0;
    out_meta.address_range_max     = 0;
    out_meta.address_range_stride  = 1;
    out_meta.address_element_size  = 0;
    out_meta.strided_element_span  = {};

    if (instruction.word_count <= 4 || result_type.kind != Type::Kind::Pointer)
    {
        return false;
    }

    // Prove the role of every index and select one exact dense varying index.
    // The analysis also retains combined dependence when this proof fails.
    const std::span<const uint32_t> index_ids = instruction.words.subspan(4, instruction.word_count - 4);
    const DenseAccessChainIndexAnalysis index_analysis = AnalyzeDenseAccessChainIndexes(index_ids, result_pointer.idx_path.size());

    const ValueMetadata& base_meta = value_meta_[base_id];
    const InvocationDependence base_dependence = base_meta.invocation_dependence;
    const InvocationDependence result_dependence = CombineInvocationDependence(base_dependence, index_analysis.dependence);

    // Downstream pointer consumers have not all migrated to the tri-state
    // metadata yet, so Varying is temporarily dual-written to the legacy flag.
    auto publish_pointer_dependence = [&](InvocationDependence dependence) {
        out_meta.invocation_dependence = dependence;
        if (dependence == InvocationDependence::Varying)
        {
            out_meta.flags |= SPS_FLAG_THREAD_SPECIFIC;
        }
    };

    if (!index_analysis.index_roles_proven)
    {
        // A failed fixed/path proof cannot safely use one representative
        // pointer when its invocation dependence is unknown or varying.
        // Preserve Invariant only when it was positively proved; otherwise
        // publish conservative variation so downstream consumers fall back.
        if (result_dependence != InvocationDependence::Invariant)
        {
#ifdef DEBUG_BUILD
            for (uint32_t index_id : index_ids)
            {
                if (value_meta_[index_id].invocation_dependence != InvocationDependence::Unknown)
                {
                    continue;
                }

                const bool has_defining_instruction = HasInstructionForResultId(index_id);
                const spv::Op defining_opcode = has_defining_instruction
                    ? instructions_[GetInstructionIndexForResultId(index_id)].opcode
                    : spv::Op::OpNop;
                const bool should_report = MarkInvocationDependenceFallbackOpcodeReported(persistent_data_, defining_opcode);
                if (!should_report)
                {
                    continue;
                }

                std::cout << "WARNING: AccessChain index %" << index_id << " has Unknown invocation dependence";
                if (has_defining_instruction)
                {
                    std::cout << " (defining opcode: " << spv::OpToString(defining_opcode) << ")";
                }
                std::cout << "; dense address-range proof is unavailable, using conservative fallback."
                          << std::endl;
            }
#endif

            publish_pointer_dependence(InvocationDependence::Varying);
        }
        return false;
    }

    // Dependence is useful independently of an exact address range. Publish it
    // after a successful complete scan even if a later proof fails.
    publish_pointer_dependence(result_dependence);

    if (!index_analysis.dense_selection.has_value())
    {
        // An all-fixed AccessChain, or a varying index without an exact dense
        // range, has no address sequence that can be recorded here.
        return false;
    }

    // Do not combine an existing base-pointer range with a new dynamic index.
    // TODO: Also reject Unknown after pointer-address dependence producers and
    // the remaining pointer transfer/chain paths are fully covered.
    if (base_meta.address_range_valid || base_dependence == InvocationDependence::Varying)
    {
        return false;
    }

    const DenseAccessChainIndexSelection& dynamic_index = *index_analysis.dense_selection;
    const uint32_t result_pointee_type_id = result_type.pointer.pointee_type_id;

    // Prove that the complete pointer path is valid for its declared types and
    // that the full dynamic index range is within the selected container.
    if (!TryProveDenseAccessChainTypedLayout(result_pointer,
                                             dynamic_index.dynamic_index_path_position,
                                             dynamic_index.dynamic_index_range))
    {
        return false;
    }

    // Build the complete candidate range, including the accessed element size,
    // and prove that the dense indexes resolve to one exact affine byte-address
    // sequence relative to a single backing base.
    DenseAccessChainAddressRange candidate_range;
    if (!TryBuildDenseAccessChainAddressRange(result_pointer,
                                              result_pointee_type_id,
                                              dynamic_index.dynamic_index_path_position,
                                              dynamic_index.dynamic_index_range,
                                              candidate_range))
    {
        return false;
    }

    // Physical ranges additionally require one unambiguous allocation that
    // contains every accessed byte, including the final element extent.
    if (result_pointer.storage_class == spv::StorageClass::StorageClassPhysicalStorageBuffer &&
        !HasUniquePhysicalAddressBacking(candidate_range.min_address,
                                         candidate_range.max_address,
                                         candidate_range.element_size))
    {
        return false;
    }

    // Commit only after index, typed-layout, affine-address, and backing proofs
    // have all succeeded, preserving atomic failure semantics.
    out_meta.address_range_valid  = true;
    out_meta.address_range_min    = candidate_range.min_address;
    out_meta.address_range_max    = candidate_range.max_address;
    out_meta.address_range_stride = candidate_range.byte_stride;
    out_meta.address_element_size = candidate_range.element_size;
    if (out_dynamic_index_selection)
    {
        *out_dynamic_index_selection = dynamic_index;
    }

    // When complete dispatch geometry is available, try to publish the pointer
    // slots in canonical invocation order without affecting the address range.
    if (simulation_data_ != nullptr &&
        simulation_data_->has_compute_num_workgroups &&
        active_compute_local_size_.valid)
    {
        const std::optional<CanonicalInvocationSequence> sequence =
            TryCollapseToCanonicalInvocationSequence(dynamic_index.dynamic_index_range,
                                                     simulation_data_->compute_num_workgroups,
                                                     active_compute_local_size_);
        if (sequence.has_value() && sequence->one_to_one)
        {
            (void)TrySetCanonicalStridedElementSpan(result_id, *sequence);
        }
    }
    return true;
}

bool SPIRVSimulator::TryQueueDenseReadSidePbufferPointers(
    uint32_t                              result_id,
    const PointerV&                       representative_slot_pointer,
    const DenseAccessChainIndexSelection& dynamic_index_selection)
{
    const ValueMetadata& result_meta = value_meta_[result_id];
    const bool result_address_range_valid = result_meta.address_range_valid &&
                                            result_meta.address_range_stride != 0 &&
                                            result_meta.address_range_max >= result_meta.address_range_min &&
                                            result_meta.address_element_size != 0 &&
                                            result_meta.address_range_stride >= result_meta.address_element_size;
    assertmc(result_address_range_valid, "Dense AccessChain result metadata address-range was violated");

    const DenseValueRangeInfo& dynamic_index_range = dynamic_index_selection.dynamic_index_range;
    const bool dynamic_index_range_valid = dynamic_index_range.valid &&
                                           dynamic_index_range.thread_dependent &&
                                           dynamic_index_range.dense_range &&
                                           dynamic_index_range.stride != 0 &&
                                           dynamic_index_range.max >= dynamic_index_range.min &&
                                           dynamic_index_range.max <= std::numeric_limits<uint32_t>::max();
    assertmc(dynamic_index_range_valid,
             "Dense AccessChain dynamic-index range contract was violated");
    assertmc(dynamic_index_selection.dynamic_index_path_position < representative_slot_pointer.idx_path.size(),
             "Dense AccessChain dynamic-index path position is out of bounds");

    const uint64_t address_span = result_meta.address_range_max - result_meta.address_range_min;
    assertmc((address_span % result_meta.address_range_stride) == 0,
             "Dense AccessChain address range must contain complete stride steps");

    const uint64_t index_span         = dynamic_index_range.max - dynamic_index_range.min;
    assertmc((index_span % dynamic_index_range.stride) == 0,
             "Dense AccessChain dynamic-index range must contain complete stride steps");

    const uint64_t address_slot_count = (address_span / result_meta.address_range_stride) + 1;
    const uint64_t slot_count = (index_span / dynamic_index_range.stride) + 1;
    assertmc(slot_count == address_slot_count,
             "Dense AccessChain address and dynamic-index ranges must describe the same slot count");

    // Bound one expansion so a valid but very large range cannot consume excessive time and memory.
    // Returning false lets Op_AccessChain preserve the representative pair and report incomplete coverage.
    if (slot_count > kMaxDenseReadSidePointerSlots)
    {
        return false;
    }

    std::vector<std::pair<PointerV, PointerV>> pending_pairs;
    pending_pairs.reserve(static_cast<size_t>(slot_count));

    const size_t dynamic_index_path_position = dynamic_index_selection.dynamic_index_path_position;
    for (uint64_t step = 0; step < slot_count; ++step)
    {
        const uint64_t logical_index = dynamic_index_range.min + (step * dynamic_index_range.stride);

        PointerV slot_pointer = representative_slot_pointer;
        slot_pointer.idx_path[dynamic_index_path_position] = static_cast<uint32_t>(logical_index);

        const std::optional<Value> loaded_value = ReadPointer(slot_pointer);
        if (!loaded_value || !std::holds_alternative<PointerV>(*loaded_value))
        {
            return false;
        }

        pending_pairs.emplace_back(slot_pointer, std::get<PointerV>(*loaded_value));
    }

    pointers_to_physical_address_pointers_.insert(
        pointers_to_physical_address_pointers_.end(), pending_pairs.begin(), pending_pairs.end());
    return true;
}

void SPIRVSimulator::InvalidateDataSourceTraceCache()
{
    ++memory_trace_epoch_;

    // Do not clear source_trace_cache_ here. A large fraction of traces are
    // pure SSA/arithmetic chains and are independent of the current reaching
    // store state. Those entries remain valid across OpStore. Entries that
    // depended on OpLoad are tagged with the epoch where they were computed
    // and are ignored after the epoch changes.
    TrimDataSourceTraceCache();
}

void SPIRVSimulator::TrimDataSourceTraceCache()
{
    // Avoid unbounded growth from stale load-dependent entries in very long
    // shaders/loops. Keep this deliberately cheap and incremental. Pure
    // entries are retained because they are valid across all memory epochs.
    constexpr size_t kMaxSourceTraceCacheEntries = 65536;
    constexpr size_t kTrimBatch = 1024;

    if (source_trace_cache_.size() <= kMaxSourceTraceCacheEntries)
    {
        return;
    }

    size_t removed = 0;
    for (auto it = source_trace_cache_.begin(); it != source_trace_cache_.end() && removed < kTrimBatch;)
    {
        if (it->second.depends_on_memory && it->second.memory_epoch != memory_trace_epoch_)
        {
            it = source_trace_cache_.erase(it);
            ++removed;
        }
        else
        {
            ++it;
        }
    }
}

std::vector<DataSourceBits> SPIRVSimulator::FindDataSourcesFromResultID(
    uint32_t result_id,
    uint32_t* property_flags)
{
    UnorderedSet<uint32_t> visiting;
    return FindDataSourcesFromResultIDImpl(result_id, property_flags, visiting, nullptr, DataTraceRole::RawValue);
}

std::vector<DataSourceBits> SPIRVSimulator::FindDataSourcesFromResultIDImpl(
    uint32_t result_id,
    uint32_t* property_flags,
    UnorderedSet<uint32_t>& visiting,
    bool* trace_depends_on_memory,
    DataTraceRole trace_role)
{
    if (!HasInstructionForResultId(result_id))
    {
        return {};
    }

    // Memoize complete traces for the current memory epoch. This is safe for
    // pure SSA chains and for OpLoad chains as long as the cache is invalidated
    // whenever the reaching-store state changes. Do not serve cached entries
    // while this id is already being expanded recursively; the cycle guard below
    // must handle that case.
    if (visiting.find(result_id) == visiting.end())
    {
        SourceTraceCacheKey cache_key = { result_id, static_cast<uint8_t>(trace_role) };
        auto                cache_it  = source_trace_cache_.find(cache_key);
        if (cache_it != source_trace_cache_.end() &&
            (!cache_it->second.depends_on_memory || cache_it->second.memory_epoch == memory_trace_epoch_))
        {
            if (property_flags && trace_role == DataTraceRole::RawValue)
            {
                *property_flags |= cache_it->second.property_flags;
            }
            if (trace_depends_on_memory)
            {
                *trace_depends_on_memory |= cache_it->second.depends_on_memory;
            }
            return cache_it->second.data_sources;
        }
    }

    if (!visiting.insert(result_id).second)
    {
        if (verbose_)
        {
            std::cout << execIndent
                      << "Cycle detected while tracing result id: "
                      << result_id << std::endl;
        }
        return {};
    }

    std::vector<DataSourceBits> results;
    UnorderedSet<DataSourceBits, DataSourceBitsHash> seen_sources;

    uint32_t           instruction_index = GetInstructionIndexForResultId(result_id);
    const Instruction& instruction       = instructions_[instruction_index];

    bool has_result = false;
    bool has_type   = false;
    spv::HasResultAndType(instruction.opcode, &has_result, &has_type);

    uint32_t type_id = 0;
    if (has_type)
    {
        type_id = instruction.words[1];
    }

    if (verbose_)
    {
        std::cout << execIndent << "Tracing value source backwards through: "
                  << result_id << " " << spv::OpToString(instruction.opcode) << std::endl;
    }

    uint32_t local_property_flags = 0;
    bool local_depends_on_memory = false;
    if (SPIRVIsFloatOp(instruction.opcode))
    {
        local_property_flags |= SPS_FLAG_IS_FLOAT_SOURCE;
    }

    if (SPIRVIsArithmeticOp(instruction.opcode))
    {
        local_property_flags |= SPS_FLAG_IS_ARITHMETIC_SOURCE;
    }

    if ((property_flags != nullptr) && (*property_flags & SPS_FLAG_IS_FLOAT_SOURCE) || (local_property_flags & SPS_FLAG_IS_FLOAT_SOURCE))
    {
        *property_flags |= local_property_flags;
        return {};
    }

    const bool propagate_value_property_flags = (trace_role == DataTraceRole::RawValue);

    auto trace_id_with_role = [&](uint32_t id, DataTraceRole child_role) {
        if (id == 0 || !HasInstructionForResultId(id))
        {
            return;
        }

        uint32_t child_property_flags = 0;
        bool child_depends_on_memory = false;

        // Only Value-role operands can directly contribute value-property flags
        // such as SPS_FLAG_IS_FLOAT_SOURCE. Address/control operands still
        // contribute their data sources, but a float used only as an index,
        // branch condition, or loop bound should not mark the output value as
        // float-derived.
        uint32_t* child_property_flags_ptr =
            (child_role == DataTraceRole::RawValue) ? &child_property_flags : nullptr;

        auto sub = FindDataSourcesFromResultIDImpl(
            id,
            child_property_flags_ptr,
            visiting,
            &child_depends_on_memory,
            child_role);

        if (child_role == DataTraceRole::RawValue)
        {
            local_property_flags |= child_property_flags;
        }

        local_depends_on_memory |= child_depends_on_memory;
        AppendDataSources(results, seen_sources, sub, verbose_);
    };

    auto trace_id = [&](uint32_t id) {
        trace_id_with_role(id, DataTraceRole::RawValue);
    };

    auto trace_address_id = [&](uint32_t id) {
        trace_id_with_role(id, DataTraceRole::Address);
    };

    auto trace_control_id = [&](uint32_t id) {
        trace_id_with_role(id, DataTraceRole::Control);
    };

    auto trace_ids = [&](const std::vector<uint32_t>& ids) {
        for (uint32_t id : ids)
        {
            trace_id(id);
        }
    };

    const std::vector<uint32_t>& id_operands = ids_per_instruction_[instruction_index];

    switch (instruction.opcode)
    {
        case spv::Op::OpSpecConstantComposite:
        case spv::Op::OpConstantComposite:
        case spv::Op::OpCompositeConstruct:
        {
            const uint32_t first_component = 3;
            uint64_t next_component_bit_offset = 0;
            for (uint32_t component_id = first_component; component_id < instruction.word_count; ++component_id)
            {
                const uint32_t source_id = instruction.words[component_id];
                if (source_id == 0 || !HasInstructionForResultId(source_id))
                {
                    continue;
                }

                uint32_t child_property_flags = 0;
                bool child_depends_on_memory = false;
                auto component_sources = FindDataSourcesFromResultIDImpl(
                    source_id,
                    &child_property_flags,
                    visiting,
                    &child_depends_on_memory,
                    DataTraceRole::RawValue);

                local_property_flags |= child_property_flags;
                local_depends_on_memory |= child_depends_on_memory;

                for (auto& component_source : component_sources)
                {
                    component_source.val_bit_offset += next_component_bit_offset;
                    AddDataSource(results, seen_sources, component_source, verbose_);
                }

                next_component_bit_offset += GetBitsizeOfType(GetTypeID(source_id));
            }
            break;
        }

        case spv::Op::OpCompositeExtract:
        {
            // Literal indices select bits from the composite but are not data
            // operands. The composite itself contributes to the value bits.
            if (!id_operands.empty())
            {
                trace_id(id_operands[0]);
            }
            break;
        }

        case spv::Op::OpVectorExtractDynamic:
        {
            // The vector contributes value bits. The dynamic index only chooses
            // which lane is read, so suppress value-property flags from it.
            if (id_operands.size() > 0)
            {
                trace_id(id_operands[0]);
            }
            if (id_operands.size() > 1)
            {
                trace_address_id(id_operands[1]);
            }
            break;
        }

        case spv::Op::OpCompositeInsert:
        {
            // Object and composite contribute value bits. CompositeInsert uses
            // literal indices, so there are no address/control ID operands here.
            trace_ids(id_operands);
            break;
        }

        case spv::Op::OpVectorInsertDynamic:
        {
            // Object and vector contribute value bits. The dynamic index only
            // chooses which lane receives the object.
            if (id_operands.size() > 0)
            {
                trace_id(id_operands[0]);
            }
            if (id_operands.size() > 1)
            {
                trace_id(id_operands[1]);
            }
            if (id_operands.size() > 2)
            {
                trace_address_id(id_operands[2]);
            }

            break;
        }

        case spv::Op::OpImageQuerySizeLod:
        case spv::Op::OpImageQuerySize:
        case spv::Op::OpFunction:
        case spv::Op::OpImageSampleImplicitLod:
        case spv::Op::OpImageSampleExplicitLod:
        case spv::Op::OpImageSampleDrefImplicitLod:
        case spv::Op::OpImageSampleDrefExplicitLod:
        case spv::Op::OpImageSampleProjImplicitLod:
        case spv::Op::OpImageSampleProjExplicitLod:
        case spv::Op::OpImageSampleProjDrefImplicitLod:
        case spv::Op::OpImageSampleProjDrefExplicitLod:
        case spv::Op::OpImageFetch:
        case spv::Op::OpImageGather:
        case spv::Op::OpImageDrefGather:
        case spv::Op::OpImageRead:
        case spv::Op::OpImageWrite:
        case spv::Op::OpImageSparseSampleImplicitLod:
        case spv::Op::OpImageSparseSampleExplicitLod:
        case spv::Op::OpImageSparseSampleDrefImplicitLod:
        case spv::Op::OpImageSparseSampleDrefExplicitLod:
        case spv::Op::OpImageSparseFetch:
        case spv::Op::OpImageSparseGather:
        case spv::Op::OpImageSparseDrefGather:
        case spv::Op::OpImageSparseRead:
        case spv::Op::OpImageSampleFootprintNV:
        case spv::Op::OpConvertUToAccelerationStructureKHR:
        case spv::Op::OpConstantSampler:
        case spv::Op::OpSampledImage:
        case spv::Op::OpImage:
        case spv::Op::OpGroupAsyncCopy:
        case spv::Op::OpReserveReadPipePackets:
        case spv::Op::OpReserveWritePipePackets:
        case spv::Op::OpGroupReserveReadPipePackets:
        case spv::Op::OpGroupReserveWritePipePackets:
        case spv::Op::OpCreateUserEvent:
        case spv::Op::OpGetDefaultQueue:
        case spv::Op::OpConstantPipeStorage:
        case spv::Op::OpCreatePipeFromPipeStorage:
        case spv::Op::OpNamedBarrierInitialize:
        case spv::Op::OpCreateTensorLayoutNV:
        case spv::Op::OpTensorLayoutSetDimensionNV:
        case spv::Op::OpTensorLayoutSetStrideNV:
        case spv::Op::OpTensorLayoutSliceNV:
        case spv::Op::OpTensorLayoutSetClampValueNV:
        case spv::Op::OpTensorLayoutSetBlockSizeNV:
        case spv::Op::OpCreateTensorViewNV:
        case spv::Op::OpTensorViewSetDimensionNV:
        case spv::Op::OpTensorViewSetStrideNV:
        case spv::Op::OpTensorViewSetClipNV:
        {
            // Images and function declarations are treated as source dead ends.
            // So are most opcodes returning opaque handles
            break;
        }

        case spv::Op::OpSpecConstant:
        {
            assertmc(HasDecorator(result_id, spv::Decoration::DecorationSpecId), "Op_SpecConstant type is not decorated with SpecId");
            uint32_t spec_id = GetDecoratorLiteral(result_id, spv::Decoration::DecorationSpecId);

            uint64_t byte_offset = 0;
            if (simulation_data_->specialization_constants &&
                (simulation_data_->specialization_constant_offsets.find(spec_id) == simulation_data_->specialization_constant_offsets.end()))
            {
                assertxc("No specialization constant data found for the given SpecId");
            }
            else if (simulation_data_->specialization_constants)
            {
                byte_offset = simulation_data_->specialization_constant_offsets[spec_id];
            }

            DataSourceBits data_source;
            data_source.location       = BitLocation::SpecConstant;
            data_source.source_ptr     = simulation_data_->specialization_constants;
            data_source.idx            = 0;
            data_source.binding_id     = spec_id;
            data_source.set_id         = 0;
            data_source.byte_offset    = byte_offset;
            data_source.bit_offset     = 0;
            data_source.bitcount       = GetBitsizeOfType(type_id);
            data_source.val_bit_offset = 0;
            AddDataSource(results, seen_sources, data_source, verbose_);
            break;
        }
        case spv::Op::OpConstant:
        case spv::Op::OpConstantTrue:
        case spv::Op::OpConstantFalse:
        case spv::Op::OpConstantNull:
        {
            DataSourceBits data_source;
            data_source.location       = BitLocation::Constant;
            data_source.source_ptr     = shader_address;
            data_source.idx            = 0;
            data_source.binding_id     = 0;
            data_source.set_id         = 0;
            uint32_t header_word_count = 5;
            data_source.byte_offset    = (instruction_index + header_word_count) * sizeof(uint32_t);
            data_source.bit_offset     = 0;
            data_source.bitcount       = GetBitsizeOfType(type_id);
            data_source.val_bit_offset = 0;
            AddDataSource(results, seen_sources, data_source, verbose_);
            break;
        }

        case spv::Op::OpAccessChain:
        case spv::Op::OpInBoundsAccessChain:
        {
            // Access chains produce pointers. Their operands affect which
            // memory location is addressed, not the value bits stored/returned
            // through that pointer. Keep the source mapping but suppress
            // value-property flags from base pointers and dynamic indices.
            for (uint32_t id : id_operands)
            {
                trace_address_id(id);
            }
            break;
        }

        case spv::Op::OpLoad:
        {
            local_depends_on_memory = true;
            uint32_t pointer_id = instruction.words[3];

            if (pointer_id >= values_.size() || std::holds_alternative<std::monostate>(values_[pointer_id]))
            {
                trace_address_id(pointer_id);
                break;
            }

            // Prefer the resolved memory-location store map. It is the
            // most up-to-date representation when the same memory was written
            // via a different but equivalent pointer ID.
            if (std::holds_alternative<PointerV>(GetValue(pointer_id)))
            {
                const PointerV& pointer = std::get<PointerV>(GetValue(pointer_id));
                const Type& target_ptype = GetTypeByTypeId(GetTargetPointerType(pointer));

                if (target_ptype.kind == Type::Kind::Image ||
                    target_ptype.kind == Type::Kind::Sampler ||
                    target_ptype.kind == Type::Kind::SampledImage ||
                    target_ptype.kind == Type::Kind::Opaque ||
                    target_ptype.kind == Type::Kind::NamedBarrier ||
                    target_ptype.kind == Type::Kind::AccelerationStructureKHR ||
                    target_ptype.kind == Type::Kind::RayQueryKHR)
                {
                    // If the pointer points to a opaque type, then we dont care about it
                    break;
                }

                std::pair<std::byte*, uint64_t> resolved_ptr = ResolvePointerV(pointer);
                PointerLocationKey key = MakePointerLocationKey(pointer, resolved_ptr.second);

                auto by_location = values_stored_by_memory_location_.find(key);
                if (by_location != values_stored_by_memory_location_.end() &&
                    by_location->second.stored_result_id != result_id)
                {
                    if (verbose_)
                    {
                        std::cout << execIndent << execIndent
                                  << "Following load/store indirection by memory location to: "
                                  << by_location->second.stored_result_id << std::endl;
                    }
                    trace_id(by_location->second.stored_result_id);
                    break;
                }

                // Fallback to exact SSA pointer ID if the location was not
                // seen. This still covers unresolvable/opaque pointer cases.
                auto by_id = values_stored_.find(pointer_id);
                if (by_id != values_stored_.end() && by_id->second.stored_result_id != result_id)
                {
                    if (verbose_)
                    {
                        std::cout << execIndent << execIndent
                                  << "Following load/store indirection by pointer id to: "
                                  << by_id->second.stored_result_id << std::endl;
                    }
                    trace_id(by_id->second.stored_result_id);
                    break;
                }

                DataSourceBits data_source;
                data_source.location      = BitLocation::StorageClass;
                data_source.source_ptr    = bit_cast<const void*>(resolved_ptr.first);
                data_source.storage_class = (spv::StorageClass)pointer.storage_class;
                data_source.idx           = 0;
                if (pointer.storage_class == spv::StorageClass::StorageClassUniformConstant ||
                    pointer.storage_class == spv::StorageClass::StorageClassUniform ||
                    pointer.storage_class == spv::StorageClass::StorageClassStorageBuffer)
                {
                    assertmc(HasDecorator(pointer.base_result_id, spv::Decoration::DecorationDescriptorSet),
                            "Missing DecorationDescriptorSet for pointee object");
                    assertmc(HasDecorator(pointer.base_result_id, spv::Decoration::DecorationBinding),
                            "Missing DecorationBinding for pointee object");

                    data_source.binding_id =
                        GetDecoratorLiteral(pointer.base_result_id, spv::Decoration::DecorationBinding);
                    data_source.set_id =
                        GetDecoratorLiteral(pointer.base_result_id, spv::Decoration::DecorationDescriptorSet);
                }
                else
                {
                    data_source.binding_id = 0;
                    data_source.set_id     = 0;
                }

                // Function memory with no reaching store is local/uninitialized
                // from the tracer's perspective; do not report it as shader input.
                if (pointer.storage_class == spv::StorageClass::StorageClassFunction)
                {
                    break;
                }

                data_source.byte_offset    = resolved_ptr.second;
                data_source.bit_offset     = 0;
                data_source.bitcount       = GetBitsizeOfTargetType(pointer);
                data_source.val_bit_offset = 0;
                AddDataSource(results, seen_sources, data_source, verbose_);
            }
            break;
        }

        case spv::Op::OpSelect:
        {
            // The condition chooses the value but does not contribute to the
            // value bits. True/false objects do contribute. This prevents a
            // float-derived condition from marking an integer output as
            // float-derived unless that float-derived value is also used in
            // the selected data. SPIR-V words: type, result, condition, obj1, obj2.
            if (instruction.word_count >= 6)
            {
                trace_control_id(instruction.words[3]);
                trace_id(instruction.words[4]);
                trace_id(instruction.words[5]);
            }
            break;
        }

        case spv::Op::OpPhi:
        {
            // Conservative: include every possible incoming value. This is
            // essential for loops, where the backedge value represents the
            // previous iteration's contribution. Cycle detection above prevents
            // infinite recursion on self-referential loop phis.
            for (uint32_t operand_index = 3; operand_index + 1 < instruction.word_count; operand_index += 2)
            {
                trace_id(instruction.words[operand_index]);
            }
            break;
        }

        case spv::Op::OpFunctionCall:
        {
            // Prefer the concrete trace captured at OpReturnValue execution time.
            auto cached = call_return_source_cache_.find(result_id);
            if (cached != call_return_source_cache_.end())
            {
                local_property_flags |= cached->second.property_flags;
                AppendDataSources(results, seen_sources, cached->second.data_sources, verbose_);
            }
            else
            {
                // Fallback: the result is at least dependent on the arguments.
                // This is conservative for unknown/external functions and still
                // useful for pointer-derived return values.
                for (uint32_t i = 4; i < instruction.word_count; ++i)
                {
                    trace_id(instruction.words[i]);
                }
            }
            break;
        }

        default:
        {
            trace_ids(id_operands);
            break;
        }
    }

    visiting.erase(result_id);

    SourceTraceCacheEntry cache_entry;
    cache_entry.memory_epoch = memory_trace_epoch_;
    cache_entry.property_flags = local_property_flags;
    cache_entry.depends_on_memory = local_depends_on_memory;
    cache_entry.data_sources = results;
    source_trace_cache_[SourceTraceCacheKey{ result_id, static_cast<uint8_t>(trace_role) }] = std::move(cache_entry);

    if (trace_depends_on_memory)
    {
        *trace_depends_on_memory |= local_depends_on_memory;
    }

    if (property_flags && propagate_value_property_flags)
    {
        *property_flags |= local_property_flags;
    }

    return results;
}

Value SPIRVSimulator::CopyValue(const Value& value) const
{
    /*
    Creates a copy of a Value object, will recursively copy all pointers
    and components.
    */

    if (std::holds_alternative<std::shared_ptr<VectorV>>(value))
    {
        std::shared_ptr<VectorV> new_vector = std::make_shared<VectorV>();
        const auto& old_elems = std::get<std::shared_ptr<VectorV>>(value)->elems;
        new_vector->elems.reserve(old_elems.size());

        for (const auto& elem : old_elems)
        {
            new_vector->elems.push_back(CopyValue(elem));
        }

        return new_vector;
    }
    else if (std::holds_alternative<std::shared_ptr<MatrixV>>(value))
    {
        std::shared_ptr<MatrixV> new_matrix = std::make_shared<MatrixV>();
        const auto& old_cols = std::get<std::shared_ptr<MatrixV>>(value)->cols;
        new_matrix->cols.reserve(old_cols.size());

        for (const auto& col : old_cols)
        {
            new_matrix->cols.push_back(CopyValue(col));
        }

        return new_matrix;
    }
    else if (std::holds_alternative<std::shared_ptr<AggregateV>>(value))
    {
        std::shared_ptr<AggregateV> new_aggregate = std::make_shared<AggregateV>();
        const auto& old_elems = std::get<std::shared_ptr<AggregateV>>(value)->elems;
        new_aggregate->elems.reserve(old_elems.size());

        for (const auto& elem : old_elems)
        {
            new_aggregate->elems.push_back(CopyValue(elem));
        }

        return new_aggregate;
    }

    return value;
}

// ---------------------------------------------------------------------------
//  Dereference and access helpers
// ---------------------------------------------------------------------------

uint64_t SPIRVSimulator::RemapHostToPhysicalPointer(uint64_t host_pointer) const
{
    if (host_pointer == 0)
    {
        return 0;
    }

    for (const auto& entry : simulation_data_->physical_address_buffers)
    {
        uint64_t buffer_address = entry.first;
        size_t   buffer_size    = entry.second.first;

        const std::byte* buffer_data = static_cast<std::byte*>(entry.second.second);

        uint64_t host_pointer_start = bit_cast<uint64_t>(&buffer_data[0]);
        uint64_t host_pointer_end   = host_pointer_start + buffer_size;
        if (host_pointer >= host_pointer_start && host_pointer < host_pointer_end)
        {
            return buffer_address + (host_pointer - host_pointer_start);
        }
    }
    return 0;
}

const std::byte* SPIRVSimulator::RemapPhysicalToHostPointer(uint64_t physical_pointer) const
{
    if (physical_pointer == 0)
    {
        return nullptr;
    }

    for (const auto& entry : simulation_data_->physical_address_buffers)
    {
        uint64_t buffer_address = entry.first;
        size_t   buffer_size    = entry.second.first;

        const std::byte* buffer_data = static_cast<std::byte*>(entry.second.second);

        if ((physical_pointer >= buffer_address) && (physical_pointer < (buffer_address + buffer_size)))
        {
            return &(buffer_data[physical_pointer - buffer_address]);
        }
    }
    return nullptr;
}

void SPIRVSimulator::MarkRelevantWrite(const PointerV& ptr)
{
    const auto storage_class = static_cast<spv::StorageClass>(ptr.storage_class);

    if (storage_class == spv::StorageClass::StorageClassOutput)
    {
        // Interpolated outputs cannot preserve pointer or descriptor metadata.
        if (HasDecorator(ptr.base_result_id, spv::Decoration::DecorationFlat))
        {
            has_buffer_writes_ = true;
        }
        return;
    }

    if (storage_class == spv::StorageClass::StorageClassFunction ||
        storage_class == spv::StorageClass::StorageClassWorkgroup ||
        storage_class == spv::StorageClass::StorageClassPrivate ||
        storage_class == spv::StorageClass::StorageClassInput ||
        storage_class == spv::StorageClass::StorageClassImage)
    {
        return;
    }

    has_buffer_writes_ = true;
}

bool SPIRVSimulator::WritePointer(const PointerV& ptr, const Value& out_value)
{
    if (is_execution_fork && (ptr.pointee_flags & SPS_FLAG_HAS_NEGATIVE_INDEX))
    {
        call_stack_.clear();
        return false;
    }

    MarkRelevantWrite(ptr);

    const Type& type = GetTypeByTypeId(ptr.base_type_id);

    // To make inputs optional
    if (ptr.pointer_handle == 0)
    {
        return true;
    }

    // These are not backed by buffers (yet, input/output is debatable and we will likely need to handle them), write to
    // the internal heaps
    if (type.pointer.storage_class == spv::StorageClass::StorageClassFunction ||
        type.pointer.storage_class == spv::StorageClass::StorageClassWorkgroup ||
        type.pointer.storage_class == spv::StorageClass::StorageClassTaskPayloadWorkgroupEXT ||
        type.pointer.storage_class == spv::StorageClass::StorageClassPrivate ||
        type.pointer.storage_class == spv::StorageClass::StorageClassInput ||
        type.pointer.storage_class == spv::StorageClass::StorageClassOutput ||
        type.pointer.storage_class == spv::StorageClass::StorageClassImage ||
        type.pointer.storage_class == spv::StorageClass::StorageClassRayPayloadKHR ||
        type.pointer.storage_class == spv::StorageClass::StorageClassIncomingRayPayloadKHR ||
        type.pointer.storage_class == spv::StorageClass::StorageClassHitAttributeKHR ||
        type.pointer.storage_class == spv::StorageClass::StorageClassCallableDataKHR ||
        type.pointer.storage_class == spv::StorageClass::StorageClassIncomingCallableDataKHR ||
        type.pointer.storage_class == spv::StorageClass::StorageClassShaderRecordBufferKHR)
    {
        Value* value = &Heap(type.pointer.storage_class)[ptr.pointer_handle];
        for (size_t depth = 0; depth < ptr.idx_path.size(); ++depth)
        {
            uint32_t indirection_index = ptr.idx_path[depth];

            if (std::holds_alternative<std::shared_ptr<AggregateV>>(*value))
            {
                const auto agg = std::get<std::shared_ptr<AggregateV>>(*value);
                if (is_execution_fork)
                {
                    // If we are exploring a fork, correctness is not important for array aggregates
                    // Conditional access to pbuffer pointer arrays will be handled regardless
                    if (indirection_index < agg->elems.size())
                    {
                        value = &agg->elems[indirection_index];
                    }
                    else
                    {
                        value = &agg->elems[agg->elems.size() - 1];
                    }
                }
                else
                {
                    assertmc(indirection_index < agg->elems.size(), "Array index OOB");
                    value = &agg->elems[indirection_index];
                }
            }
            else if (std::holds_alternative<std::shared_ptr<VectorV>>(*value))
            {
                auto vec = std::get<std::shared_ptr<VectorV>>(*value);

                assertmc(indirection_index < vec->elems.size(), "Vector index OOB");

                value = &vec->elems[indirection_index];
            }
            else if (std::holds_alternative<std::shared_ptr<MatrixV>>(*value))
            {
                auto matrix = std::get<std::shared_ptr<MatrixV>>(*value);

                assertmc(indirection_index < matrix->cols.size(), "Matrix index OOB");

                value = &matrix->cols[indirection_index];
            }
            else
            {
                assertxc("Pointer dereference into non-composite object");
            }
        }

        *value = out_value;
    }
    // Write back to the input buffers here
    else if (type.pointer.storage_class == spv::StorageClass::StorageClassStorageBuffer ||
             type.pointer.storage_class == spv::StorageClass::StorageClassPhysicalStorageBuffer)
    {
        if (flags_ & ERROR_RAISE_ON_BUFFERS_INCOMPLETE)
        {
            if (ptr.pointee_flags & SPS_FLAG_IS_UNINITIALIZED_BINDING)
            {
                std::cout << "ERROR: OpVariable tried to write to a storage buffer when the ERROR_RAISE_ON_BUFFERS_INCOMPLETE flag was set, but the buffer was not initialized" << std::endl;
                assertxc("ERROR: OpVariable tried to write to a storage buffer when the ERROR_RAISE_ON_BUFFERS_INCOMPLETE flag was set, but the buffer was not initialized");
            }
        }

        std::pair<std::byte*, uint64_t> resolved_ptr = ResolvePointerV(ptr);

        if (resolved_ptr.first == 0)
        {
            return true;
        }

        std::byte* external_pointer = resolved_ptr.first + resolved_ptr.second;

        uint32_t target_type_id = GetTargetPointerType(ptr);
        WriteValue(external_pointer, target_type_id, out_value);
    }
    else if (type.pointer.storage_class == spv::StorageClass::StorageClassUniform)
    {
        if (flags_ & ERROR_RAISE_ON_BUFFERS_INCOMPLETE)
        {
            if (ptr.pointee_flags & SPS_FLAG_IS_UNINITIALIZED_BINDING)
            {
                std::cout << "OpVariable tried to write to a uniform buffer when the ERROR_RAISE_ON_BUFFERS_INCOMPLETE flag was set, but the buffer was not initialized" << std::endl;
                assertxc("ERROR: OpVariable tried to write to a uniform buffer when the ERROR_RAISE_ON_BUFFERS_INCOMPLETE flag was set, but the buffer was not initialized");
            }
        }

        uint32_t pointee_type_id = type.pointer.pointee_type_id;

        const Type& type = GetTypeByTypeId(pointee_type_id);

        // storageBuffer: opTypeStruct + BufferBlock
        if ((type.kind == Type::Kind::Struct) && (HasDecorator(pointee_type_id, spv::Decoration::DecorationBlock) ||
             HasDecorator(pointee_type_id, spv::Decoration::DecorationBufferBlock)))
        {
            std::pair<std::byte*, uint64_t> resolved_ptr = ResolvePointerV(ptr);
            if (resolved_ptr.first == 0)
            {
                return true;
            }

            std::byte* external_pointer = resolved_ptr.first + resolved_ptr.second;

            uint32_t target_type_id = GetTargetPointerType(ptr);
            WriteValue(external_pointer, target_type_id, out_value);
        }
        else
        {
            assertxc("Write to Uniform storage class");
        }
    }
    else if (type.pointer.storage_class == spv::StorageClass::StorageClassPushConstant ||
             type.pointer.storage_class == spv::StorageClass::StorageClassUniformConstant)
    {
        assertxc("Write to invalid/constant storage class");
    }
    else
    {
        assertxc("Unhandled storage class in WritePointer, add support to continue");
    }

    return true;
}

std::optional<Value> SPIRVSimulator::ReadPointer(const PointerV& ptr)
{
    if (is_execution_fork && (ptr.pointee_flags & SPS_FLAG_HAS_NEGATIVE_INDEX))
    {
        call_stack_.clear();
        return std::nullopt;
    }

    const Type& type = GetTypeByTypeId(ptr.base_type_id);

    if ((flags_ & ERROR_RAISE_ON_BUFFERS_INCOMPLETE) && ptr.pointer_handle == 0 &&
        type.pointer.storage_class == spv::StorageClass::StorageClassPushConstant)
    {
        assertxc("Tried to read from the push constant buffer but the buffer was not initialized");
    }

    // To make inputs optional
    if (ptr.pointer_handle == 0)
    {
        uint32_t target_type_id = GetTargetPointerType(ptr);
        return MakeDefault(target_type_id);
    }

    // These are stored on the internal heaps
    if (type.pointer.storage_class == spv::StorageClass::StorageClassFunction ||
        type.pointer.storage_class == spv::StorageClass::StorageClassWorkgroup ||
        type.pointer.storage_class == spv::StorageClass::StorageClassTaskPayloadWorkgroupEXT ||
        type.pointer.storage_class == spv::StorageClass::StorageClassPrivate ||
        type.pointer.storage_class == spv::StorageClass::StorageClassInput ||
        type.pointer.storage_class == spv::StorageClass::StorageClassOutput ||
        type.pointer.storage_class == spv::StorageClass::StorageClassImage ||
        type.pointer.storage_class == spv::StorageClass::StorageClassRayPayloadKHR ||
        type.pointer.storage_class == spv::StorageClass::StorageClassIncomingRayPayloadKHR ||
        type.pointer.storage_class == spv::StorageClass::StorageClassHitAttributeKHR ||
        type.pointer.storage_class == spv::StorageClass::StorageClassCallableDataKHR ||
        type.pointer.storage_class == spv::StorageClass::StorageClassIncomingCallableDataKHR ||
        type.pointer.storage_class == spv::StorageClass::StorageClassShaderRecordBufferKHR)
    {
        Value* value = &Heap(type.pointer.storage_class)[ptr.pointer_handle];
        for (size_t depth = 0; depth < ptr.idx_path.size(); ++depth)
        {
            uint32_t indirection_index = ptr.idx_path[depth];

            if (std::holds_alternative<std::shared_ptr<AggregateV>>(*value))
            {
                const auto agg = std::get<std::shared_ptr<AggregateV>>(*value);

                if (indirection_index >= agg->elems.size())
                {
                    uint32_t target_type_id = GetTargetPointerType(ptr);
                    const Type& target_type = GetTypeByTypeId(target_type_id);

                    if (target_type.kind == Type::Kind::RuntimeArray || target_type.kind == Type::Kind::Array)
                    {
                        #ifdef DEBUG_BUILD
                        {
                            std::cout << "SPIR-V simulator: Array access index: " << indirection_index << " is out of bounds, clamping to last element as a workaround while debugging" << std::endl;

                            indirection_index = agg->elems.size() - 1;
                        }
                        #else
                        {
                            std::cout << "SPIR-V simulator: ERROR: Array index OOB" << std::endl;
                        }
                        #endif
                    }
                    else
                    {
                        std::cout << "SPIR-V simulator: ERROR: Struct index OOB" << std::endl;
                        if (is_execution_fork)
                        {
                            std::cout << "SPIR-V simulator: Corrupt struct access in execution fork, terminating the fork." << std::endl;
                            call_stack_.clear();
                            return std::nullopt;
                        }
                    }
                }

                value = &agg->elems[indirection_index];
            }
            else if (std::holds_alternative<std::shared_ptr<VectorV>>(*value))
            {
                auto vec = std::get<std::shared_ptr<VectorV>>(*value);
                if (indirection_index >= vec->elems.size())
                {
                    #ifdef DEBUG_BUILD
                    {
                        std::cout << "SPIR-V simulator: Vector access index: " << indirection_index << " is out of bounds, clamping to last element as a workaround while debugging" << std::endl;

                        indirection_index = vec->elems.size() - 1;
                    }
                    #else
                    {
                        std::cout << "SPIR-V simulator: ERROR: Vector index OOB" << std::endl;
                    }
                   #endif
                }
                value = &vec->elems[indirection_index];
            }
            else if (std::holds_alternative<std::shared_ptr<MatrixV>>(*value))
            {
                auto matrix = std::get<std::shared_ptr<MatrixV>>(*value);
                if (indirection_index >= matrix->cols.size())
                {
                    #ifdef DEBUG_BUILD
                    {
                        std::cout << "SPIR-V simulator: Matrix column access index: " << indirection_index << " is out of bounds, clamping to last element as a workaround while debugging" << std::endl;

                        indirection_index = matrix->cols.size() - 1;
                    }
                    #else
                    {
                        std::cout << "SPIR-V simulator: ERROR: Matrix column index OOB" << std::endl;
                    }
                    #endif
                }
                value = &matrix->cols[indirection_index];
            }
            else
            {
                assertxc("Pointer dereference into non-composite object");
            }
        }

        return *value;
    }
    // These can/should have input pointers
    else if (type.pointer.storage_class == spv::StorageClass::StorageClassPushConstant ||
             type.pointer.storage_class == spv::StorageClass::StorageClassUniform ||
             type.pointer.storage_class == spv::StorageClass::StorageClassUniformConstant ||
             type.pointer.storage_class == spv::StorageClass::StorageClassStorageBuffer ||
             type.pointer.storage_class == spv::StorageClass::StorageClassPhysicalStorageBuffer)
    {
        if (flags_ & ERROR_RAISE_ON_BUFFERS_INCOMPLETE)
        {
            if (ptr.pointee_flags & SPS_FLAG_IS_UNINITIALIZED_BINDING)
            {
                std::cout << "ERROR: OpVariable tried to read from a uniform or storage buffer when the ERROR_RAISE_ON_BUFFERS_INCOMPLETE flag was set, but the buffer was not initialized" << std::endl;
                assertxc("ERROR: OpVariable tried to read from a uniform or storage buffer when the ERROR_RAISE_ON_BUFFERS_INCOMPLETE flag was set, but the buffer was not initialized");
            }
        }

        std::pair<std::byte*, uint64_t> resolved_ptr = ResolvePointerV(ptr);
        if (resolved_ptr.first == 0)
        {
            uint32_t target_type_id = GetTargetPointerType(ptr);
            return MakeDefault(target_type_id);
        }
        const std::byte* external_pointer = resolved_ptr.first + resolved_ptr.second;

        std::vector<uint32_t> buffer_data;
        uint32_t target_type_id = GetTargetPointerType(ptr);
        ReadWords(external_pointer, target_type_id, buffer_data);

        const uint32_t* buffer_pointer = buffer_data.data();
        return MakeDefault(target_type_id, &(buffer_pointer));
    }
    else
    {
        assertxc("Unhandled storage class in ReadPointer, add support to continue");
    }

    // TODO: Remove this when we replace the asserts
    Value value;
    return value;
}

const Value& SPIRVSimulator::GetValue(uint32_t result_id) const
{
    assertmc(!std::holds_alternative<std::monostate>(values_[result_id]), "Access to undefined variable");

    return values_[result_id];
}

uint64_t SPIRVSimulator::GetArrayLength(uint32_t length_id) const
{
    const Value& length_value = GetValue(length_id);

    if (std::holds_alternative<uint64_t>(length_value))
    {
        return std::get<uint64_t>(length_value);
    }

    if (std::holds_alternative<int64_t>(length_value))
    {
        int64_t signed_length = std::get<int64_t>(length_value);
        assertmc(signed_length >= 0, "Array length is negative");
        return static_cast<uint64_t>(signed_length);
    }

    assertmc(false, "Array length has unexpected type");
    return 0;
}

void SPIRVSimulator::SetValue(uint32_t result_id, const Value& value, bool clear_meta)
{
    values_[result_id] = value;

    if (clear_meta)
    {
        value_meta_[result_id] = {0};
    }
}

// ---------------------------------------------------------------------------
//  Ext Import implementations
// ---------------------------------------------------------------------------

void SPIRVSimulator::GLSLExtHandler(uint32_t                         type_id,
                                    uint32_t                         result_id,
                                    uint32_t                         instruction_literal,
                                    const std::span<const uint32_t>& operand_words)
{
    const Type& type = GetTypeByTypeId(type_id);

	    switch (instruction_literal)
	    {
	        case 1:
	        { // Round
	            const Value& operand = GetValue(operand_words[0]);

	            if (type.kind == Type::Kind::Vector)
	            {
	                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
	                        "Operands not of vector type in GLSLExtHandler::round");

	                Value result     = std::make_shared<VectorV>();
	                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

	                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

	                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
	                {
	                    Value elem_result = (double)std::round(std::get<double>(vec->elems[i]));
	                    result_vec->elems.push_back(elem_result);
	                }

	                SetValue(result_id, result_vec);
	            }
	            else if (type.kind == Type::Kind::Float)
	            {
	                Value result = (double)std::round(std::get<double>(operand));
	                SetValue(result_id, result);
	            }
	            else
	            {
	                assertxc("Invalid type encountered in GLSLExtHandler");
	            }

	            TransferFlags(result_id, operand_words[0]);
	            break;
	        }
	        case 2:
	        { // RoundEven
	            const Value& operand = GetValue(operand_words[0]);

	            if (type.kind == Type::Kind::Vector)
	            {
	                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
	                        "Operands not of vector type in GLSLExtHandler::roundEven");

	                Value result     = std::make_shared<VectorV>();
	                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

	                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

	                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
	                {
	                    double tval = std::get<double>(vec->elems[i]);
	                    double floor_val = std::floor(tval);
	                    double frac = tval - floor_val;
	                    double elem_result = floor_val;
	                    if (frac > 0.5 || (frac == 0.5 && std::fmod(std::abs(floor_val), 2.0) != 0.0))
	                    {
	                        elem_result = floor_val + 1.0;
	                    }
	                    result_vec->elems.push_back(elem_result);
	                }

	                SetValue(result_id, result_vec);
	            }
	            else if (type.kind == Type::Kind::Float)
	            {
	                double tval = std::get<double>(operand);
	                double floor_val = std::floor(tval);
	                double frac = tval - floor_val;
	                double result = floor_val;
	                if (frac > 0.5 || (frac == 0.5 && std::fmod(std::abs(floor_val), 2.0) != 0.0))
	                {
	                    result = floor_val + 1.0;
	                }
	                SetValue(result_id, result);
	            }
	            else
	            {
	                assertxc("Invalid type encountered in GLSLExtHandler");
	            }

	            TransferFlags(result_id, operand_words[0]);
	            break;
	        }
	        case 3:
	        { // Trunc
	            const Value& operand = GetValue(operand_words[0]);

	            if (type.kind == Type::Kind::Vector)
	            {
	                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
	                        "Operands not of vector type in GLSLExtHandler::trunc");

	                Value result     = std::make_shared<VectorV>();
	                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

	                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

	                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
	                {
	                    Value elem_result = (double)std::trunc(std::get<double>(vec->elems[i]));
	                    result_vec->elems.push_back(elem_result);
	                }

	                SetValue(result_id, result_vec);
	            }
	            else if (type.kind == Type::Kind::Float)
	            {
	                Value result = (double)std::trunc(std::get<double>(operand));
	                SetValue(result_id, result);
	            }
	            else
	            {
	                assertxc("Invalid type encountered in GLSLExtHandler");
	            }

	            TransferFlags(result_id, operand_words[0]);
	            break;
	        }
	        case 4:
	        { // FAbs
	            const Value& operand = GetValue(operand_words[0]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                      "Operands not of vector type in GLSLExtHandler::FAbs");

                Value result = std::make_shared<VectorV>();
                auto result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    Value elem_result = (double)std::abs(std::get<double>(vec->elems[i]));
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                Value result = (double)std::abs(std::get<double>(operand));
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

	            TransferFlags(result_id, operand_words[0]);
	            break;
	        }
	        case 5:
	        { // SAbs
	            const Value& operand = GetValue(operand_words[0]);

	            if (type.kind == Type::Kind::Vector)
	            {
	                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
	                        "Operands not of vector type in GLSLExtHandler::SAbs");

	                Value result     = std::make_shared<VectorV>();
	                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

	                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

	                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
	                {
	                    int64_t tval;
	                    if (std::holds_alternative<uint64_t>(vec->elems[i]))
	                    {
	                        tval = bit_cast<int64_t>(std::get<uint64_t>(vec->elems[i]));
	                    }
	                    else
	                    {
	                        tval = std::get<int64_t>(vec->elems[i]);
	                    }
	                    Value elem_result = (int64_t)std::abs(tval);
	                    result_vec->elems.push_back(elem_result);
	                }

	                SetValue(result_id, result_vec);
	            }
	            else if (type.kind == Type::Kind::Int)
	            {
	                int64_t tval;
	                if (std::holds_alternative<uint64_t>(operand))
	                {
	                    tval = bit_cast<int64_t>(std::get<uint64_t>(operand));
	                }
	                else
	                {
	                    tval = std::get<int64_t>(operand);
	                }
	                Value result = (int64_t)std::abs(tval);
	                SetValue(result_id, result);
	            }
	            else
	            {
	                assertxc("Invalid type encountered in GLSLExtHandler");
	            }

	            TransferFlags(result_id, operand_words[0]);
	            break;
	        }
	        case 6:
	        { // FSign
	            const Value& operand = GetValue(operand_words[0]);

	            if (type.kind == Type::Kind::Vector)
	            {
	                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
	                        "Operands not of vector type in GLSLExtHandler::FSign");

	                Value result     = std::make_shared<VectorV>();
	                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

	                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

	                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
	                {
	                    double tval = std::get<double>(vec->elems[i]);
	                    Value elem_result = 0.0;
	                    if (tval > 0.0)
	                    {
	                        elem_result = 1.0;
	                    }
	                    else if (tval < 0.0)
	                    {
	                        elem_result = -1.0;
	                    }
	                    result_vec->elems.push_back(elem_result);
	                }

	                SetValue(result_id, result_vec);
	            }
	            else if (type.kind == Type::Kind::Float)
	            {
	                double tval = std::get<double>(operand);
	                Value result = 0.0;
	                if (tval > 0.0)
	                {
	                    result = 1.0;
	                }
	                else if (tval < 0.0)
	                {
	                    result = -1.0;
	                }
	                SetValue(result_id, result);
	            }
	            else
	            {
	                assertxc("Invalid type encountered in GLSLExtHandler");
	            }

	            TransferFlags(result_id, operand_words[0]);
	            break;
	        }
	        case 7:
	        { // SSign
	            const Value& operand = GetValue(operand_words[0]);

	            if (type.kind == Type::Kind::Vector)
	            {
	                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
	                        "Operands not of vector type in GLSLExtHandler::SSign");

	                Value result     = std::make_shared<VectorV>();
	                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

	                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

	                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
	                {
	                    int64_t tval;
	                    if (std::holds_alternative<uint64_t>(vec->elems[i]))
	                    {
	                        tval = bit_cast<int64_t>(std::get<uint64_t>(vec->elems[i]));
	                    }
	                    else
	                    {
	                        tval = std::get<int64_t>(vec->elems[i]);
	                    }
	                    int64_t elem_result = 0;
	                    if (tval > 0)
	                    {
	                        elem_result = 1;
	                    }
	                    else if (tval < 0)
	                    {
	                        elem_result = -1;
	                    }
	                    result_vec->elems.push_back(elem_result);
	                }

	                SetValue(result_id, result_vec);
	            }
	            else if (type.kind == Type::Kind::Int)
	            {
	                int64_t tval;
	                if (std::holds_alternative<uint64_t>(operand))
	                {
	                    tval = bit_cast<int64_t>(std::get<uint64_t>(operand));
	                }
	                else
	                {
	                    tval = std::get<int64_t>(operand);
	                }
	                int64_t result = 0;
	                if (tval > 0)
	                {
	                    result = 1;
	                }
	                else if (tval < 0)
	                {
	                    result = -1;
	                }
	                SetValue(result_id, result);
	            }
	            else
	            {
	                assertxc("Invalid type encountered in GLSLExtHandler");
	            }

	            TransferFlags(result_id, operand_words[0]);
	            break;
	        }
	        case 8:
	        { // Floor
	            const Value& operand = GetValue(operand_words[0]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                      "Operands not of vector type in GLSLExtHandler::floor");

                Value result = std::make_shared<VectorV>();
                auto result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    Value elem_result = (double)std::floor(std::get<double>(vec->elems[i]));
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                Value result = (double)std::floor(std::get<double>(operand));
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            break;
        }
        case 9:
        { // Ceil
            const Value& operand = GetValue(operand_words[0]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                        "Operands not of vector type in GLSLExtHandler::ceil");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    Value elem_result = (double)std::ceil(std::get<double>(vec->elems[i]));
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                Value result = (double)std::ceil(std::get<double>(operand));
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            break;
        }
        case 10:
        { // Fract
            const Value& operand = GetValue(operand_words[0]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                        "Operands not of vector type in GLSLExtHandler::fract");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    double tval        = std::get<double>(vec->elems[i]);
                    Value  elem_result = tval - std::floor(tval);
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                double tval   = std::get<double>(operand);
                Value  result = tval - std::floor(tval);
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            break;
        }
        case 13:
        { // Sin
            const Value& operand = GetValue(operand_words[0]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                        "Operands not of vector type in GLSLExtHandler::sin");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    Value elem_result = (double)std::sin(std::get<double>(vec->elems[i]));
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                Value result = (double)std::sin(std::get<double>(operand));
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            break;
        }
        case 14:
        { // Cos
            const Value& operand = GetValue(operand_words[0]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                        "Operands not of vector type in GLSLExtHandler::cos");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    Value elem_result = (double)std::cos(std::get<double>(vec->elems[i]));
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                Value result = (double)std::cos(std::get<double>(operand));
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            break;
        }
        case 15:
        { // Tan
            const Value& operand = GetValue(operand_words[0]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                        "Operands not of vector type in GLSLExtHandler::tan");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    Value elem_result = (double)std::tan(std::get<double>(vec->elems[i]));
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                Value result = (double)std::tan(std::get<double>(operand));
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            break;
        }
	case 16:
	{ // Asin
            const Value& operand = GetValue(operand_words[0]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                        "Operands not of vector type in GLSLExtHandler::tan");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    Value elem_result = (double)std::asin(std::get<double>(vec->elems[i]));
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                Value result = (double)std::asin(std::get<double>(operand));
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            break;
	}
	case 17:
	{ // Acos
            const Value& operand = GetValue(operand_words[0]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                        "Operands not of vector type in GLSLExtHandler::tan");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    Value elem_result = (double)std::acos(std::get<double>(vec->elems[i]));
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                Value result = (double)std::acos(std::get<double>(operand));
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            break;
	}
        case 25:
        { // Atan2
            const Value& y = GetValue(operand_words[0]);
            const Value& x = GetValue(operand_words[1]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(y) &&
                            std::holds_alternative<std::shared_ptr<VectorV>>(x),
                        "Operands not of vector type in GLSLExtHandler::atan2");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto yvec = std::get<std::shared_ptr<VectorV>>(y);
                auto xvec = std::get<std::shared_ptr<VectorV>>(x);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    Value elem_result =
                        (double)std::atan2(std::get<double>(yvec->elems[i]), std::get<double>(xvec->elems[i]));
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                Value result = (double)std::atan2(std::get<double>(y), std::get<double>(x));
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            TransferFlags(result_id, operand_words[1]);
            break;
        }
        case 26:
        { // Pow
            const Value& base     = GetValue(operand_words[0]);
            const Value& exponent = GetValue(operand_words[1]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(base) &&
                            std::holds_alternative<std::shared_ptr<VectorV>>(exponent),
                        "Operands not of vector type in GLSLExtHandler::pow");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto basevec = std::get<std::shared_ptr<VectorV>>(base);
                auto expvec  = std::get<std::shared_ptr<VectorV>>(exponent);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    Value elem_result =
                        (double)std::pow(std::get<double>(basevec->elems[i]), std::get<double>(expvec->elems[i]));
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                Value result = (double)std::pow(std::get<double>(base), std::get<double>(exponent));
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            TransferFlags(result_id, operand_words[1]);
            break;
        }
    case 27:
        { // Exp
            const Value& operand = GetValue(operand_words[0]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                        "Operands not of vector type in GLSLExtHandler::exp");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    Value elem_result = (double)std::exp(std::get<double>(vec->elems[i]));
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                Value result = (double)std::exp(std::get<double>(operand));
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler exp2");
            }

            TransferFlags(result_id, operand_words[0]);
            break;
        }
    case 28:
        { // Log
            const Value& operand = GetValue(operand_words[0]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                        "Operands not of vector type in GLSLExtHandler::log");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    Value elem_result = (double)std::log(std::get<double>(vec->elems[i]));
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                Value result = (double)std::log(std::get<double>(operand));
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler log");
            }

            TransferFlags(result_id, operand_words[0]);
            break;
        }
    case 29:
        { // exp2
            const Value& operand = GetValue(operand_words[0]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                        "Operands not of vector type in GLSLExtHandler::exp2");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    Value elem_result = (double)std::exp2(std::get<double>(vec->elems[i]));
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                Value result = (double)std::exp2(std::get<double>(operand));
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler exp2");
            }

            TransferFlags(result_id, operand_words[0]);
            break;
        }
    case 30:
        { // log2
            const Value& operand = GetValue(operand_words[0]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                        "Operands not of vector type in GLSLExtHandler::log2");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    Value elem_result = (double)std::log2(std::get<double>(vec->elems[i]));
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                Value result = (double)std::log2(std::get<double>(operand));
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            break;
        }
	    case 31:
	        { // Sqrt
	            const Value& operand = GetValue(operand_words[0]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                        "Operands not of vector type in GLSLExtHandler::sqrt");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    Value elem_result = (double)std::sqrt(std::get<double>(vec->elems[i]));
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                Value result = (double)std::sqrt(std::get<double>(operand));
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

	            TransferFlags(result_id, operand_words[0]);
	            break;
	        }
	    case 32:
	        { // InverseSqrt
	            const Value& operand = GetValue(operand_words[0]);

	            if (type.kind == Type::Kind::Vector)
	            {
	                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
	                        "Operands not of vector type in GLSLExtHandler::inverseSqrt");

	                Value result     = std::make_shared<VectorV>();
	                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

	                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

	                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
	                {
	                    Value elem_result = (double)(1.0 / std::sqrt(std::get<double>(vec->elems[i])));
	                    result_vec->elems.push_back(elem_result);
	                }

	                SetValue(result_id, result_vec);
	            }
	            else if (type.kind == Type::Kind::Float)
	            {
	                Value result = (double)(1.0 / std::sqrt(std::get<double>(operand)));
	                SetValue(result_id, result);
	            }
	            else
	            {
	                assertxc("Invalid type encountered in GLSLExtHandler");
	            }

	            TransferFlags(result_id, operand_words[0]);
	            break;
	        }
                case 33:
                { // Determinant
                    const Value& operand      = GetValue(operand_words[0]);
                    const Type&  operand_type = GetTypeByResultId(operand_words[0]);

                    assertmc(type.kind == Type::Kind::Float,
                             "Result type for Determinant must be a float");
                    assertmc(operand_type.kind == Type::Kind::Matrix,
                             "Operand for Determinant must be a matrix");
                    assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(operand),
                             "Operand does not contain a matrix in GLSLExtHandler::determinant");

                    const Type& column_type = GetTypeByTypeId(operand_type.matrix.col_type_id);
                    assertmc(column_type.kind == Type::Kind::Vector,
                             "Determinant matrix column type must be a vector");
                    const Type& component_type = GetTypeByTypeId(column_type.vector.elem_type_id);
                    assertmc(component_type.kind == Type::Kind::Float &&
                                 component_type.scalar.width == type.scalar.width,
                             "Determinant matrix components must match the result type");
                    assertmc(operand_type.matrix.col_count == column_type.vector.elem_count,
                             "Operand for Determinant must be a square matrix");
                    assertmc(operand_type.matrix.col_count >= 2 && operand_type.matrix.col_count <= 4,
                             "Unsupported matrix size for Determinant");

                    const auto&    matrix = std::get<std::shared_ptr<MatrixV>>(operand);
                    const uint32_t size   = operand_type.matrix.col_count;
                    assertmc(matrix->cols.size() == size,
                             "Determinant matrix value does not match its type");

                    double values[4][4] = {};
                    for (uint32_t column = 0; column < size; ++column)
                    {
                        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(matrix->cols[column]),
                                 "Determinant matrix column does not contain a vector");
                        const auto& column_value = std::get<std::shared_ptr<VectorV>>(matrix->cols[column]);
                        assertmc(column_value->elems.size() == size,
                                 "Determinant matrix column value does not match its type");
                        for (uint32_t row = 0; row < size; ++row)
                        {
                            assertmc(std::holds_alternative<double>(column_value->elems[row]),
                                     "Determinant matrix element is not a float");
                            values[row][column] = std::get<double>(column_value->elems[row]);
                        }
                    }

                    const auto determinant3 = [](double a00,
                                                 double a01,
                                                 double a02,
                                                 double a10,
                                                 double a11,
                                                 double a12,
                                                 double a20,
                                                 double a21,
                                                 double a22) {
                        return a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) +
                               a02 * (a10 * a21 - a11 * a20);
                    };

                    double result = 0.0;
                    if (size == 2)
                    {
                        result = values[0][0] * values[1][1] - values[0][1] * values[1][0];
                    }
                    else if (size == 3)
                    {
                        result = determinant3(values[0][0],
                                              values[0][1],
                                              values[0][2],
                                              values[1][0],
                                              values[1][1],
                                              values[1][2],
                                              values[2][0],
                                              values[2][1],
                                              values[2][2]);
                    }
                    else
                    {
                        result = values[0][0] * determinant3(values[1][1],
                                                             values[1][2],
                                                             values[1][3],
                                                             values[2][1],
                                                             values[2][2],
                                                             values[2][3],
                                                             values[3][1],
                                                             values[3][2],
                                                             values[3][3]) -
                                 values[0][1] * determinant3(values[1][0],
                                                             values[1][2],
                                                             values[1][3],
                                                             values[2][0],
                                                             values[2][2],
                                                             values[2][3],
                                                             values[3][0],
                                                             values[3][2],
                                                             values[3][3]) +
                                 values[0][2] * determinant3(values[1][0],
                                                             values[1][1],
                                                             values[1][3],
                                                             values[2][0],
                                                             values[2][1],
                                                             values[2][3],
                                                             values[3][0],
                                                             values[3][1],
                                                             values[3][3]) -
                                 values[0][3] * determinant3(values[1][0],
                                                             values[1][1],
                                                             values[1][2],
                                                             values[2][0],
                                                             values[2][1],
                                                             values[2][2],
                                                             values[3][0],
                                                             values[3][1],
                                                             values[3][2]);
                    }

                    SetValue(result_id, result);
                    TransferFlags(result_id, operand_words[0]);
                    break;
                }
    case 34:
        { // MatrixInverse
            const Value& matrix_val = GetValue(operand_words[0]);
            assertmc(type.kind == Type::Kind::Matrix,
                    "Result not of matrix type in GLSLExtHandler::matrixInverse");
            assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(matrix_val),
                    "Operand not of matrix type in GLSLExtHandler::matrixInverse");

            const Type& col_type = GetTypeByTypeId(type.matrix.col_type_id);
            assertmc(col_type.kind == Type::Kind::Vector && col_type.vector.elem_count == type.matrix.col_count,
                    "Matrix is not square in GLSLExtHandler::matrixInverse");

            const uint32_t size = type.matrix.col_count;
            auto source = std::get<std::shared_ptr<MatrixV>>(matrix_val);
            assertmc(source->cols.size() == size,
                    "Invalid column count in GLSLExtHandler::matrixInverse");

            std::vector<std::vector<double>> augmented(size, std::vector<double>(size * 2, 0.0));
            for (uint32_t col = 0; col < size; ++col)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(source->cols[col]),
                        "Matrix column is not a vector in GLSLExtHandler::matrixInverse");
                auto source_col = std::get<std::shared_ptr<VectorV>>(source->cols[col]);
                assertmc(source_col->elems.size() == size,
                        "Invalid row count in GLSLExtHandler::matrixInverse");
                for (uint32_t row = 0; row < size; ++row)
                {
                    augmented[row][col] = std::get<double>(source_col->elems[row]);
                }
                augmented[col][size + col] = 1.0;
            }

            bool singular = false;
            for (uint32_t pivot_col = 0; pivot_col < size; ++pivot_col)
            {
                uint32_t pivot_row = pivot_col;
                for (uint32_t row = pivot_col + 1; row < size; ++row)
                {
                    if (std::abs(augmented[row][pivot_col]) > std::abs(augmented[pivot_row][pivot_col]))
                    {
                        pivot_row = row;
                    }
                }
                if (augmented[pivot_row][pivot_col] == 0.0)
                {
                    singular = true;
                    break;
                }
                std::swap(augmented[pivot_col], augmented[pivot_row]);

                double pivot = augmented[pivot_col][pivot_col];
                for (uint32_t col = 0; col < size * 2; ++col)
                {
                    augmented[pivot_col][col] /= pivot;
                }
                for (uint32_t row = 0; row < size; ++row)
                {
                    if (row == pivot_col)
                    {
                        continue;
                    }
                    double factor = augmented[row][pivot_col];
                    for (uint32_t col = 0; col < size * 2; ++col)
                    {
                        augmented[row][col] -= factor * augmented[pivot_col][col];
                    }
                }
            }

            if (singular)
            {
                SetValue(result_id, MakeDefault(type_id));
                SetIsArbitrary(result_id);
                TransferFlags(result_id, operand_words[0]);
                break;
            }

            auto result = std::make_shared<MatrixV>();
            for (uint32_t col = 0; col < size; ++col)
            {
                auto result_col = std::make_shared<VectorV>();
                for (uint32_t row = 0; row < size; ++row)
                {
                    result_col->elems.push_back(augmented[row][size + col]);
                }
                result->cols.push_back(result_col);
            }
            SetValue(result_id, result);
            TransferFlags(result_id, operand_words[0]);
            break;
        }
	    case 37:
	{ // FMin
	            const Value& operand_1 = GetValue(operand_words[0]);
            const Value& operand_2 = GetValue(operand_words[1]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand_1) &&
                            std::holds_alternative<std::shared_ptr<VectorV>>(operand_2),
                        "Operands not of vector type in GLSLExtHandler::umin");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto operand_1_val = std::get<std::shared_ptr<VectorV>>(operand_1);
                auto operand_2_val = std::get<std::shared_ptr<VectorV>>(operand_2);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    assertmc(std::holds_alternative<double>(operand_1_val->elems[i]), "Elements are not floats in FMin vector operand 1");
                    assertmc(std::holds_alternative<double>(operand_2_val->elems[i]), "Elements are not floats in FMin vector operand 2");

                    result_vec->elems.push_back(std::min(std::get<double>(operand_1_val->elems[i]),
                                            std::get<double>(operand_2_val->elems[i])));
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                Value result;

                result = std::min(std::get<double>(operand_1), std::get<double>(operand_2));

                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler for FMin");
            }

            TransferFlags(result_id, operand_words[0]);
            TransferFlags(result_id, operand_words[1]);
            break;
        }
    case 38:
        { // UMin
            const Value& operand_1 = GetValue(operand_words[0]);
            const Value& operand_2 = GetValue(operand_words[1]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand_1) &&
                            std::holds_alternative<std::shared_ptr<VectorV>>(operand_2),
                        "Operands not of vector type in GLSLExtHandler::umin");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto operand_1_val = std::get<std::shared_ptr<VectorV>>(operand_1);
                auto operand_2_val = std::get<std::shared_ptr<VectorV>>(operand_2);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    uint64_t elem_result;
                    if (std::holds_alternative<uint64_t>(operand_1_val->elems[i]) &&
                        std::holds_alternative<uint64_t>(operand_2_val->elems[i]))
                    {
                        elem_result = std::min(std::get<uint64_t>(operand_1_val->elems[i]),
                                               std::get<uint64_t>(operand_2_val->elems[i]));
                    }
                    else if (std::holds_alternative<uint64_t>(operand_1_val->elems[i]) &&
                             std::holds_alternative<int64_t>(operand_2_val->elems[i]))
                    {
                        elem_result = std::min(std::get<uint64_t>(operand_1_val->elems[i]),
                                               bit_cast<uint64_t>(std::get<int64_t>(operand_2_val->elems[i])));
                    }
                    else if (std::holds_alternative<int64_t>(operand_1_val->elems[i]) &&
                             std::holds_alternative<uint64_t>(operand_2_val->elems[i]))
                    {
                        elem_result = std::min(bit_cast<uint64_t>(std::get<int64_t>(operand_1_val->elems[i])),
                                               std::get<uint64_t>(operand_2_val->elems[i]));
                    }
                    else if (std::holds_alternative<int64_t>(operand_1_val->elems[i]) &&
                             std::holds_alternative<int64_t>(operand_2_val->elems[i]))
                    {
                        elem_result = std::min(bit_cast<uint64_t>(std::get<int64_t>(operand_1_val->elems[i])),
                                               bit_cast<uint64_t>(std::get<int64_t>(operand_2_val->elems[i])));
                    }
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Int)
            {
                Value result;
                if (std::holds_alternative<uint64_t>(operand_1) && std::holds_alternative<uint64_t>(operand_2))
                {
                    result = std::min(std::get<uint64_t>(operand_1), std::get<uint64_t>(operand_2));
                }
                else if (std::holds_alternative<uint64_t>(operand_1) && std::holds_alternative<int64_t>(operand_2))
                {
                    result = std::min(std::get<uint64_t>(operand_1), bit_cast<uint64_t>(std::get<int64_t>(operand_2)));
                }
                else if (std::holds_alternative<int64_t>(operand_1) && std::holds_alternative<uint64_t>(operand_2))
                {
                    result = std::min(bit_cast<uint64_t>(std::get<int64_t>(operand_1)), std::get<uint64_t>(operand_2));
                }
                else if (std::holds_alternative<int64_t>(operand_1) && std::holds_alternative<int64_t>(operand_2))
                {
                    result = std::min(bit_cast<uint64_t>(std::get<int64_t>(operand_1)),
                                      bit_cast<uint64_t>(std::get<int64_t>(operand_2)));
                }

                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            TransferFlags(result_id, operand_words[1]);
            break;
        }
    case 39:
        { // SMin
            const Value& operand_1 = GetValue(operand_words[0]);
            const Value& operand_2 = GetValue(operand_words[1]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand_1) &&
                            std::holds_alternative<std::shared_ptr<VectorV>>(operand_2),
                        "Operands not of vector type in GLSLExtHandler::smin");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto operand_1_val = std::get<std::shared_ptr<VectorV>>(operand_1);
                auto operand_2_val = std::get<std::shared_ptr<VectorV>>(operand_2);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    int64_t elem_result;
                    if (std::holds_alternative<uint64_t>(operand_1_val->elems[i]) &&
                        std::holds_alternative<uint64_t>(operand_2_val->elems[i]))
                    {
                        elem_result = std::min(bit_cast<int64_t>(std::get<uint64_t>(operand_1_val->elems[i])),
                                               bit_cast<int64_t>(std::get<uint64_t>(operand_2_val->elems[i])));
                    }
                    else if (std::holds_alternative<uint64_t>(operand_1_val->elems[i]) &&
                             std::holds_alternative<int64_t>(operand_2_val->elems[i]))
                    {
                        elem_result = std::min(bit_cast<int64_t>(std::get<uint64_t>(operand_1_val->elems[i])),
                                               std::get<int64_t>(operand_2_val->elems[i]));
                    }
                    else if (std::holds_alternative<int64_t>(operand_1_val->elems[i]) &&
                             std::holds_alternative<uint64_t>(operand_2_val->elems[i]))
                    {
                        elem_result = std::min(std::get<int64_t>(operand_1_val->elems[i]),
                                               bit_cast<int64_t>(std::get<uint64_t>(operand_2_val->elems[i])));
                    }
                    else if (std::holds_alternative<int64_t>(operand_1_val->elems[i]) &&
                             std::holds_alternative<int64_t>(operand_2_val->elems[i]))
                    {
                        elem_result = std::min(std::get<int64_t>(operand_1_val->elems[i]),
                                               std::get<int64_t>(operand_2_val->elems[i]));
                    }
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Int)
            {
                Value result;
                if (std::holds_alternative<uint64_t>(operand_1) && std::holds_alternative<uint64_t>(operand_2))
                {
                    result = std::min(bit_cast<int64_t>(std::get<uint64_t>(operand_1)),
                                      bit_cast<int64_t>(std::get<uint64_t>(operand_2)));
                }
                else if (std::holds_alternative<uint64_t>(operand_1) && std::holds_alternative<int64_t>(operand_2))
                {
                    result = std::min(bit_cast<int64_t>(std::get<uint64_t>(operand_1)), std::get<int64_t>(operand_2));
                }
                else if (std::holds_alternative<int64_t>(operand_1) && std::holds_alternative<uint64_t>(operand_2))
                {
                    result = std::min(std::get<int64_t>(operand_1), bit_cast<int64_t>(std::get<uint64_t>(operand_2)));
                }
                else if (std::holds_alternative<int64_t>(operand_1) && std::holds_alternative<int64_t>(operand_2))
                {
                    result = std::min(std::get<int64_t>(operand_1), std::get<int64_t>(operand_2));
                }

                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            TransferFlags(result_id, operand_words[1]);
            break;
        }
    case 40:
        { // FMax
            const Value& operand_1 = GetValue(operand_words[0]);
            const Value& operand_2 = GetValue(operand_words[1]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand_1) &&
                            std::holds_alternative<std::shared_ptr<VectorV>>(operand_2),
                        "Operands not of vector type in GLSLExtHandler::fmax");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto operand_1_val = std::get<std::shared_ptr<VectorV>>(operand_1);
                auto operand_2_val = std::get<std::shared_ptr<VectorV>>(operand_2);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    double elem_result =
                        std::max(std::get<double>(operand_1_val->elems[i]), std::get<double>(operand_2_val->elems[i]));
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                Value result = std::max(std::get<double>(operand_1), std::get<double>(operand_2));
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            TransferFlags(result_id, operand_words[1]);
            break;
        }
    case 41:
        { // UMax
            const Value& operand_1 = GetValue(operand_words[0]);
            const Value& operand_2 = GetValue(operand_words[1]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand_1) &&
                            std::holds_alternative<std::shared_ptr<VectorV>>(operand_2),
                        "Operands not of vector type in GLSLExtHandler::umax");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto operand_1_val = std::get<std::shared_ptr<VectorV>>(operand_1);
                auto operand_2_val = std::get<std::shared_ptr<VectorV>>(operand_2);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    uint64_t elem_result;
                    if (std::holds_alternative<uint64_t>(operand_1_val->elems[i]) &&
                        std::holds_alternative<uint64_t>(operand_2_val->elems[i]))
                    {
                        elem_result = std::max(std::get<uint64_t>(operand_1_val->elems[i]),
                                               std::get<uint64_t>(operand_2_val->elems[i]));
                    }
                    else if (std::holds_alternative<uint64_t>(operand_1_val->elems[i]) &&
                             std::holds_alternative<int64_t>(operand_2_val->elems[i]))
                    {
                        elem_result = std::max(std::get<uint64_t>(operand_1_val->elems[i]),
                                               bit_cast<uint64_t>(std::get<int64_t>(operand_2_val->elems[i])));
                    }
                    else if (std::holds_alternative<int64_t>(operand_1_val->elems[i]) &&
                             std::holds_alternative<uint64_t>(operand_2_val->elems[i]))
                    {
                        elem_result = std::max(bit_cast<uint64_t>(std::get<int64_t>(operand_1_val->elems[i])),
                                               std::get<uint64_t>(operand_2_val->elems[i]));
                    }
                    else if (std::holds_alternative<int64_t>(operand_1_val->elems[i]) &&
                             std::holds_alternative<int64_t>(operand_2_val->elems[i]))
                    {
                        elem_result = std::max(bit_cast<uint64_t>(std::get<int64_t>(operand_1_val->elems[i])),
                                               bit_cast<uint64_t>(std::get<int64_t>(operand_2_val->elems[i])));
                    }
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Int)
            {
                Value result;
                if (std::holds_alternative<uint64_t>(operand_1) && std::holds_alternative<uint64_t>(operand_2))
                {
                    result = std::max(std::get<uint64_t>(operand_1), std::get<uint64_t>(operand_2));
                }
                else if (std::holds_alternative<uint64_t>(operand_1) && std::holds_alternative<int64_t>(operand_2))
                {
                    result = std::max(std::get<uint64_t>(operand_1), bit_cast<uint64_t>(std::get<int64_t>(operand_2)));
                }
                else if (std::holds_alternative<int64_t>(operand_1) && std::holds_alternative<uint64_t>(operand_2))
                {
                    result = std::max(bit_cast<uint64_t>(std::get<int64_t>(operand_1)), std::get<uint64_t>(operand_2));
                }
                else if (std::holds_alternative<int64_t>(operand_1) && std::holds_alternative<int64_t>(operand_2))
                {
                    result = std::max(bit_cast<uint64_t>(std::get<int64_t>(operand_1)),
                                      bit_cast<uint64_t>(std::get<int64_t>(operand_2)));
                }

                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            TransferFlags(result_id, operand_words[1]);
            break;
        }
    case 42:
        { // SMax
            const Value& operand_1 = GetValue(operand_words[0]);
            const Value& operand_2 = GetValue(operand_words[1]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand_1) &&
                            std::holds_alternative<std::shared_ptr<VectorV>>(operand_2),
                        "Operands not of vector type in GLSLExtHandler::smax");

                const Type& elem_type = GetTypeByTypeId(type.vector.elem_type_id);
                assertmc(elem_type.kind == Type::Kind::Int,
                        "SMax vector elements must be integers");

                Value result        = std::make_shared<VectorV>();
                auto  result_vec    = std::get<std::shared_ptr<VectorV>>(result);
                auto  operand_1_val = std::get<std::shared_ptr<VectorV>>(operand_1);
                auto  operand_2_val = std::get<std::shared_ptr<VectorV>>(operand_2);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    const int64_t lhs = SignExtendToInt64(GetIntegerBits(operand_1_val->elems[i]),
                                                          elem_type.scalar.width);
                    const int64_t rhs = SignExtendToInt64(GetIntegerBits(operand_2_val->elems[i]),
                                                          elem_type.scalar.width);
                    const int64_t elem_result = std::max(lhs, rhs);
                    if (elem_type.scalar.is_signed)
                    {
                        result_vec->elems.push_back(elem_result);
                    }
                    else
                    {
                        result_vec->elems.push_back(
                            MaskToWidth(bit_cast<uint64_t>(elem_result), elem_type.scalar.width));
                    }
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Int)
            {
                const int64_t lhs = SignExtendToInt64(GetIntegerBits(operand_1), type.scalar.width);
                const int64_t rhs = SignExtendToInt64(GetIntegerBits(operand_2), type.scalar.width);
                const int64_t result = std::max(lhs, rhs);
                if (type.scalar.is_signed)
                {
                    SetValue(result_id, result);
                }
                else
                {
                    SetValue(result_id, MaskToWidth(bit_cast<uint64_t>(result), type.scalar.width));
                }
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler for SMax");
            }

            TransferFlags(result_id, operand_words[0]);
            TransferFlags(result_id, operand_words[1]);
            break;
        }
    case 43:
        { // FClamp
            const Value& operand = GetValue(operand_words[0]);
            const Value& min_val = GetValue(operand_words[1]);
            const Value& max_val = GetValue(operand_words[2]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand) &&
                            std::holds_alternative<std::shared_ptr<VectorV>>(min_val) &&
                            std::holds_alternative<std::shared_ptr<VectorV>>(max_val),
                        "Operands not of vector type in GLSLExtHandler::fclamp");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto vec     = std::get<std::shared_ptr<VectorV>>(operand);
                auto min_vec = std::get<std::shared_ptr<VectorV>>(min_val);
                auto max_vec = std::get<std::shared_ptr<VectorV>>(max_val);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    Value elem_result = (double)std::clamp(std::get<double>(vec->elems[i]),
                                                           std::get<double>(min_vec->elems[i]),
                                                           std::get<double>(max_vec->elems[i]));
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                Value result =
                    (double)std::clamp(std::get<double>(operand), std::get<double>(min_val), std::get<double>(max_val));
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            TransferFlags(result_id, operand_words[1]);
            TransferFlags(result_id, operand_words[2]);
            break;
        }
    case 44:
        { // UClamp
            const Value& operand = GetValue(operand_words[0]);
            const Value& min_val = GetValue(operand_words[1]);
            const Value& max_val = GetValue(operand_words[2]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand) &&
                            std::holds_alternative<std::shared_ptr<VectorV>>(min_val) &&
                            std::holds_alternative<std::shared_ptr<VectorV>>(max_val),
                        "Operands not of vector type in GLSLExtHandler::uclamp");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto vec     = std::get<std::shared_ptr<VectorV>>(operand);
                auto min_vec = std::get<std::shared_ptr<VectorV>>(min_val);
                auto max_vec = std::get<std::shared_ptr<VectorV>>(max_val);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    Value elem_result = (uint64_t)std::clamp(std::get<uint64_t>(vec->elems[i]),
                                                             std::get<uint64_t>(min_vec->elems[i]),
                                                             std::get<uint64_t>(max_vec->elems[i]));
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Int)
            {
                Value result = (uint64_t)std::clamp(
                    std::get<uint64_t>(operand), std::get<uint64_t>(min_val), std::get<uint64_t>(max_val));
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            TransferFlags(result_id, operand_words[1]);
            TransferFlags(result_id, operand_words[2]);
            break;
        }
    case 45:
        { // SClamp
            const Value& operand = GetValue(operand_words[0]);
            const Value& min_val = GetValue(operand_words[1]);
            const Value& max_val = GetValue(operand_words[2]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand) &&
                            std::holds_alternative<std::shared_ptr<VectorV>>(min_val) &&
                            std::holds_alternative<std::shared_ptr<VectorV>>(max_val),
                        "Operands not of vector type in GLSLExtHandler::sclamp");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto vec     = std::get<std::shared_ptr<VectorV>>(operand);
                auto min_vec = std::get<std::shared_ptr<VectorV>>(min_val);
                auto max_vec = std::get<std::shared_ptr<VectorV>>(max_val);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    Value elem_result = (int64_t)std::clamp(std::get<int64_t>(vec->elems[i]),
                                                            std::get<int64_t>(min_vec->elems[i]),
                                                            std::get<int64_t>(max_vec->elems[i]));
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Int)
            {
                Value result = (int64_t)std::clamp(
                    std::get<int64_t>(operand), std::get<int64_t>(min_val), std::get<int64_t>(max_val));
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            TransferFlags(result_id, operand_words[1]);
            TransferFlags(result_id, operand_words[2]);
            break;
        }
	    case 46:
	        { // FMix
	            const Value& x = GetValue(operand_words[0]);
            const Value& y = GetValue(operand_words[1]);
            const Value& a = GetValue(operand_words[2]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(x) &&
                            std::holds_alternative<std::shared_ptr<VectorV>>(y) &&
                            std::holds_alternative<std::shared_ptr<VectorV>>(a),
                        "Operands not of vector type in GLSLExtHandler::fmix");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto xvec = std::get<std::shared_ptr<VectorV>>(x);
                auto yvec = std::get<std::shared_ptr<VectorV>>(y);
                auto avec = std::get<std::shared_ptr<VectorV>>(a);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    double x_d         = std::get<double>(xvec->elems[i]);
                    double y_d         = std::get<double>(yvec->elems[i]);
                    double a_d         = std::get<double>(avec->elems[i]);
                    Value  elem_result = (double)(x_d * (1 - a_d) + y_d * a_d);
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                double x_d    = std::get<double>(x);
                double y_d    = std::get<double>(y);
                double a_d    = std::get<double>(a);
                Value  result = (double)(x_d * (1 - a_d) + y_d * a_d);
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            TransferFlags(result_id, operand_words[1]);
	            TransferFlags(result_id, operand_words[2]);
	            break;
	        }
	    case 48:
	        { // Step
	            const Value& edge = GetValue(operand_words[0]);
	            const Value& x    = GetValue(operand_words[1]);

	            if (type.kind == Type::Kind::Vector)
	            {
	                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(edge) &&
	                            std::holds_alternative<std::shared_ptr<VectorV>>(x),
	                        "Operands not of vector type in GLSLExtHandler::step");

	                Value result     = std::make_shared<VectorV>();
	                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

	                auto edge_vec = std::get<std::shared_ptr<VectorV>>(edge);
	                auto x_vec    = std::get<std::shared_ptr<VectorV>>(x);

	                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
	                {
	                    double edge_d      = std::get<double>(edge_vec->elems[i]);
	                    double x_d         = std::get<double>(x_vec->elems[i]);
	                    Value  elem_result = x_d < edge_d ? 0.0 : 1.0;
	                    result_vec->elems.push_back(elem_result);
	                }

	                SetValue(result_id, result_vec);
	            }
	            else if (type.kind == Type::Kind::Float)
	            {
	                double edge_d = std::get<double>(edge);
	                double x_d    = std::get<double>(x);
	                Value  result = x_d < edge_d ? 0.0 : 1.0;
	                SetValue(result_id, result);
	            }
	            else
	            {
	                assertxc("Invalid type encountered in GLSLExtHandler");
	            }

	            TransferFlags(result_id, operand_words[0]);
	            TransferFlags(result_id, operand_words[1]);
	            break;
	        }
	    case 49:
	        { // SmoothStep
	            const Value& edge0 = GetValue(operand_words[0]);
	            const Value& edge1 = GetValue(operand_words[1]);
	            const Value& x     = GetValue(operand_words[2]);

	            if (type.kind == Type::Kind::Vector)
	            {
	                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(edge0) &&
	                            std::holds_alternative<std::shared_ptr<VectorV>>(edge1) &&
	                            std::holds_alternative<std::shared_ptr<VectorV>>(x),
	                        "Operands not of vector type in GLSLExtHandler::smoothstep");

	                Value result     = std::make_shared<VectorV>();
	                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

	                auto edge0_vec = std::get<std::shared_ptr<VectorV>>(edge0);
	                auto edge1_vec = std::get<std::shared_ptr<VectorV>>(edge1);
	                auto x_vec     = std::get<std::shared_ptr<VectorV>>(x);

	                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
	                {
	                    double edge0_d = std::get<double>(edge0_vec->elems[i]);
	                    double edge1_d = std::get<double>(edge1_vec->elems[i]);
	                    double x_d     = std::get<double>(x_vec->elems[i]);
	                    double t       = std::clamp((x_d - edge0_d) / (edge1_d - edge0_d), 0.0, 1.0);
	                    Value  elem_result = t * t * (3.0 - 2.0 * t);
	                    result_vec->elems.push_back(elem_result);
	                }

	                SetValue(result_id, result_vec);
	            }
	            else if (type.kind == Type::Kind::Float)
	            {
	                double edge0_d = std::get<double>(edge0);
	                double edge1_d = std::get<double>(edge1);
	                double x_d     = std::get<double>(x);
	                double t       = std::clamp((x_d - edge0_d) / (edge1_d - edge0_d), 0.0, 1.0);
	                Value  result  = t * t * (3.0 - 2.0 * t);
	                SetValue(result_id, result);
	            }
	            else
	            {
	                assertxc("Invalid type encountered in GLSLExtHandler");
	            }

	            TransferFlags(result_id, operand_words[0]);
	            TransferFlags(result_id, operand_words[1]);
	            TransferFlags(result_id, operand_words[2]);
	            break;
	        }
    case 50:
        { // Fma
            const Value& a_val = GetValue(operand_words[0]);
            const Value& b_val = GetValue(operand_words[1]);
            const Value& c_val = GetValue(operand_words[2]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(a_val) &&
                            std::holds_alternative<std::shared_ptr<VectorV>>(b_val) &&
                            std::holds_alternative<std::shared_ptr<VectorV>>(c_val),
                        "Operands not of vector type in GLSLExtHandler::fma");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto a_vec = std::get<std::shared_ptr<VectorV>>(a_val);
                auto b_vec = std::get<std::shared_ptr<VectorV>>(b_val);
                auto c_vec = std::get<std::shared_ptr<VectorV>>(c_val);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    Value elem_result = (double)(std::get<double>(a_vec->elems[i]) * std::get<double>(b_vec->elems[i]) +
                                                 std::get<double>(c_vec->elems[i]));
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                Value result = (double)(std::get<double>(a_val) * std::get<double>(b_val) + std::get<double>(c_val));
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            TransferFlags(result_id, operand_words[1]);
            TransferFlags(result_id, operand_words[2]);
            break;
        }
    case 58:
        { // PackHalf2x16
            const Value& operand      = GetValue(operand_words[0]);
            const Type&  operand_type = GetTypeByResultId(operand_words[0]);

            assertmc(type.kind == Type::Kind::Int && type.scalar.width == 32,
                    "Result type for PackHalf2x16 must be a 32-bit int");
            assertmc(operand_type.kind == Type::Kind::Vector && operand_type.vector.elem_count == 2,
                    "Operand for PackHalf2x16 must be a two-component vector");

            const Type& elem_type = GetTypeByTypeId(operand_type.vector.elem_type_id);
            assertmc(elem_type.kind == Type::Kind::Float,
                    "Operand elements for PackHalf2x16 must be floats");

            auto     vec    = std::get<std::shared_ptr<VectorV>>(operand);
            uint32_t low    = FloatToHalfBits(static_cast<float>(std::get<double>(vec->elems[0])));
            uint32_t high   = FloatToHalfBits(static_cast<float>(std::get<double>(vec->elems[1])));
            uint32_t packed = low | (high << 16);

            if (type.scalar.is_signed)
            {
                SetValue(result_id, static_cast<int64_t>(bit_cast<int32_t>(packed)));
            }
            else
            {
                SetValue(result_id, static_cast<uint64_t>(packed));
            }

            TransferFlags(result_id, operand_words[0]);
            break;
        }
    case 62:
        { // UnpackHalf2x16
            const Value& operand      = GetValue(operand_words[0]);
            const Type&  operand_type = GetTypeByResultId(operand_words[0]);

            assertmc(type.kind == Type::Kind::Vector && type.vector.elem_count == 2,
                    "Result type for UnpackHalf2x16 must be a two-component vector");
            assertmc(operand_type.kind == Type::Kind::Int && operand_type.scalar.width == 32,
                    "Operand for UnpackHalf2x16 must be a 32-bit int");

            const Type& elem_type = GetTypeByTypeId(type.vector.elem_type_id);
            assertmc(elem_type.kind == Type::Kind::Float,
                    "Result elements for UnpackHalf2x16 must be floats");

            uint32_t packed;
            if (std::holds_alternative<uint64_t>(operand))
            {
                packed = static_cast<uint32_t>(std::get<uint64_t>(operand));
            }
            else
            {
                packed = bit_cast<uint32_t>(static_cast<int32_t>(std::get<int64_t>(operand)));
            }

            Value result     = std::make_shared<VectorV>();
            auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);
            result_vec->elems.push_back(static_cast<double>(HalfBitsToFloat(static_cast<uint16_t>(packed & 0xffffu))));
            result_vec->elems.push_back(static_cast<double>(HalfBitsToFloat(static_cast<uint16_t>(packed >> 16))));

            SetValue(result_id, result_vec);
            TransferFlags(result_id, operand_words[0]);
            break;
        }
    case 66:
        { // Length
            const Value& operand      = GetValue(operand_words[0]);
            const Type&  operand_type = GetTypeByResultId(operand_words[0]);

            if (operand_type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                        "Operands not of vector type in GLSLExtHandler::length");

                const Type& elem_type = GetTypeByTypeId(operand_type.vector.elem_type_id);

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

                double len_sum = 0.0;
                for (uint32_t i = 0; i < operand_type.vector.elem_count; ++i)
                {
                    if (elem_type.kind == Type::Kind::Float)
                    {
                        len_sum += std::get<double>(vec->elems[i]) * std::get<double>(vec->elems[i]);
                    }
                    else if (elem_type.kind == Type::Kind::Int)
                    {
                        if (elem_type.scalar.is_signed)
                        {
                            len_sum += std::get<int64_t>(vec->elems[i]) * std::get<int64_t>(vec->elems[i]);
                        }
                        else
                        {
                            len_sum += std::get<uint64_t>(vec->elems[i]) * std::get<uint64_t>(vec->elems[i]);
                        }
                    }
                    else
                    {
                        assertxc("Unhandled type in vector operand for GLSL length");
                    }
                }

                len_sum = std::sqrt(len_sum);
                SetValue(result_id, len_sum);
            }
            else if (operand_type.kind == Type::Kind::Float)
            {
                SetValue(result_id, operand);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            break;
        }
    case 67:
        { // Distance
            const Value& operand1      = GetValue(operand_words[0]);
            const Value& operand2      = GetValue(operand_words[1]);
            const Type&  operand_type1 = GetTypeByResultId(operand_words[0]);
            const Type&  operand_type2 = GetTypeByResultId(operand_words[1]);

            assertmc(operand_type1.kind == operand_type2.kind,
                    "Operand types do not match in GLSLExtHandler::distance");

            double distance_squared = 0.0;
            if (operand_type1.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand1) &&
                            std::holds_alternative<std::shared_ptr<VectorV>>(operand2),
                        "Operands not of vector type in GLSLExtHandler::distance");
                assertmc(operand_type1.vector.elem_count == operand_type2.vector.elem_count,
                        "Operand vector sizes do not match in GLSLExtHandler::distance");

                const Type& elem_type1 = GetTypeByTypeId(operand_type1.vector.elem_type_id);
                const Type& elem_type2 = GetTypeByTypeId(operand_type2.vector.elem_type_id);
                assertmc(elem_type1.kind == Type::Kind::Float && elem_type2.kind == Type::Kind::Float,
                        "Distance vector operands must contain floats");

                auto vec1 = std::get<std::shared_ptr<VectorV>>(operand1);
                auto vec2 = std::get<std::shared_ptr<VectorV>>(operand2);
                for (uint32_t i = 0; i < operand_type1.vector.elem_count; ++i)
                {
                    const double difference = std::get<double>(vec1->elems[i]) - std::get<double>(vec2->elems[i]);
                    distance_squared += difference * difference;
                }
            }
            else if (operand_type1.kind == Type::Kind::Float)
            {
                const double difference = std::get<double>(operand1) - std::get<double>(operand2);
                distance_squared = difference * difference;
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler::distance");
            }

            SetValue(result_id, std::sqrt(distance_squared));
            TransferFlags(result_id, operand_words[0]);
            TransferFlags(result_id, operand_words[1]);
            break;
        }
    case 68:
        { // Cross
            const Value& operand1 = GetValue(operand_words[0]);
            const Value& operand2 = GetValue(operand_words[1]);

            assertmc(type.vector.elem_count == 3, "Result type does not have 3 components in GLSLExtHandler::cross");
            assertmc(type.kind == Type::Kind::Vector, "Result type not of vector type in GLSLExtHandler::cross");

            Value result     = std::make_shared<VectorV>();
            auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

            auto vec1 = std::get<std::shared_ptr<VectorV>>(operand1);
            auto vec2 = std::get<std::shared_ptr<VectorV>>(operand2);

            result_vec->elems.push_back(std::get<double>(vec1->elems[1]) * std::get<double>(vec2->elems[2]) - std::get<double>(vec2->elems[1]) * std::get<double>(vec1->elems[2]));

            result_vec->elems.push_back(std::get<double>(vec1->elems[2]) * std::get<double>(vec2->elems[0]) - std::get<double>(vec2->elems[2]) * std::get<double>(vec1->elems[0]));

            result_vec->elems.push_back(std::get<double>(vec1->elems[0]) * std::get<double>(vec2->elems[1]) - std::get<double>(vec2->elems[0]) * std::get<double>(vec1->elems[1]));

            SetValue(result_id, result_vec);

            TransferFlags(result_id, operand_words[0]);
            TransferFlags(result_id, operand_words[1]);

            break;
        }
    case 69:
        { // Normalize
            const Value& operand = GetValue(operand_words[0]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                        "Operands not of vector type in GLSLExtHandler::normalize");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto vec = std::get<std::shared_ptr<VectorV>>(operand);

                double len_sum = 0.0;
                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    len_sum += std::get<double>(vec->elems[i]) * std::get<double>(vec->elems[i]);
                }

                len_sum = std::sqrt(len_sum);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    Value elem_result = std::get<double>(vec->elems[i]) / len_sum;
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                Value result = (double)1.0;
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            break;
        }
    case 71:
        { // Reflect
            /*
            For the incident vector I and surface orientation N, the result is the reflection direction:

            I - 2 * dot(N, I) * N

            N must already be normalized in order to achieve the desired result.

            The operands must all be a scalar or vector whose component type is floating-point.

            Result Type and the type of all operands must be the same type.
            */
            const Value& i_val = GetValue(operand_words[0]);
            const Value& n_val = GetValue(operand_words[1]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(i_val) &&
                            std::holds_alternative<std::shared_ptr<VectorV>>(n_val),
                        "Operands not of vector type in GLSLExtHandler::reflect");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto i_vec = std::get<std::shared_ptr<VectorV>>(i_val);
                auto n_vec = std::get<std::shared_ptr<VectorV>>(n_val);

                double dot_val = 0.0;
                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    dot_val += std::get<double>(i_vec->elems[i]) * std::get<double>(n_vec->elems[i]);
                }

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    double i_d = std::get<double>(i_vec->elems[i]);
                    double n_d = std::get<double>(n_vec->elems[i]);
                    double elem_result = i_d - 2.0 * dot_val * n_d;
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                double i_d = std::get<double>(i_val);
                double n_d = std::get<double>(n_val);
                double result = i_d - 2.0 * (i_d * n_d) * n_d;
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

            TransferFlags(result_id, operand_words[0]);
            TransferFlags(result_id, operand_words[1]);
            break;
        }
    case 72:
    {
        // Refract
        // For the incident vector I and surface normal N, and the ratio of indices of refraction eta, the result is the refraction vector. The result is computed by
        //
        // k = 1.0 - eta * eta * (1.0 - dot(N, I) * dot(N, I))
        //
        // if k < 0.0 the result is 0.0
        //
        // otherwise, the result is eta * I - (eta * dot(N, I) + sqrt(k)) * N
        //
        // This computation assumes the input parameters for the incident vector I and the surface normal N are already normalized.
        //
        // The type of I and N must be a scalar or vector with a floating-point component type.
        //
        // The type of eta must be a floating-point scalar.
        //
        // Result Type, the type of I, the type of N, and the type of eta must all have the same component type.
        const Value& i_val = GetValue(operand_words[0]);
        const Value& n_val = GetValue(operand_words[1]);
        const Value& eta_val = GetValue(operand_words[2]);
        Type eta_type = GetTypeByResultId(operand_words[2]);
        assertmc(eta_type.kind == Type::Kind::Float, "GLSLExtHandler::refract eta must be float scalar.");

        double eta_d = std::get<double>(eta_val);
        if (type.kind == Type::Kind::Vector)
        {
            assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(i_val) &&
                        std::holds_alternative<std::shared_ptr<VectorV>>(n_val) &&
                        std::holds_alternative<double>(eta_val),
                    "Operands not of vector type in GLSLExtHandler::refract");

            Value result     = std::make_shared<VectorV>();
            auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

            auto i_vec = std::get<std::shared_ptr<VectorV>>(i_val);
            auto n_vec = std::get<std::shared_ptr<VectorV>>(n_val);

            double dot_val = 0.0;
            for (uint32_t i = 0; i < type.vector.elem_count; ++i)
            {
                dot_val += std::get<double>(i_vec->elems[i]) * std::get<double>(n_vec->elems[i]);
            }

            for (uint32_t i = 0; i < type.vector.elem_count; ++i)
            {
                double i_d = std::get<double>(i_vec->elems[i]);
                double n_d = std::get<double>(n_vec->elems[i]);

                double k = 1.0 - eta_d * eta_d * (1.0 - i_d * n_d * i_d * n_d);
                double elem_result = 0;
                if (k > 0.0)
                {
                    elem_result = eta_d * i_d - (eta_d * n_d * i_d + std::sqrt(k)) * n_d;
                }
                result_vec->elems.push_back(elem_result);
            }

            SetValue(result_id, result_vec);
        }
        else if (type.kind == Type::Kind::Float)
        {
            double i_d = std::get<double>(i_val);
            double n_d = std::get<double>(n_val);
            double k = 1.0 - eta_d * eta_d * (1.0 - i_d * n_d * i_d * n_d);
            double result = 0;
            if (k > 0.0)
            {
                result = eta_d * i_d - (eta_d * n_d * i_d + std::sqrt(k)) * n_d;
            }

            SetValue(result_id, result);
        }
        else
        {
            assertxc("Invalid type encountered in GLSLExtHandler");
        }

        TransferFlags(result_id, operand_words[0]);
        TransferFlags(result_id, operand_words[1]);
        break;
    }
    case 73:
        { // FindILsb
            const Value& operand = GetValue(operand_words[0]);
            const Type& operand_type = GetTypeByResultId(operand_words[0]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                        "Operand not of vector type in GLSLExtHandler::FindILsb");
                assertmc(operand_type.kind == Type::Kind::Vector,
                        "FindILsb operand type must be a vector");
                const Type& operand_elem_type = GetTypeByTypeId(operand_type.vector.elem_type_id);
                const Type& result_elem_type = GetTypeByTypeId(type.vector.elem_type_id);
                assertmc(operand_elem_type.kind == Type::Kind::Int,
                        "FindILsb input elements must be integers");
                assertmc(result_elem_type.kind == Type::Kind::Int,
                        "FindILsb result elements must be integers");

                Value result = std::make_shared<VectorV>();
                auto result_vec = std::get<std::shared_ptr<VectorV>>(result);
                auto operand_vec = std::get<std::shared_ptr<VectorV>>(operand);
                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    const uint64_t bits = MaskToWidth(GetIntegerBits(operand_vec->elems[i]), operand_elem_type.scalar.width);
                    const int64_t index = bits == 0 ? int64_t{-1} : static_cast<int64_t>(std::countr_zero(bits));
                    if (result_elem_type.scalar.is_signed) result_vec->elems.push_back(index);
                    else result_vec->elems.push_back(MaskToWidth(bit_cast<uint64_t>(index), result_elem_type.scalar.width));
                }
                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Int)
            {
                assertmc(operand_type.kind == Type::Kind::Int,
                        "FindILsb operand must be an integer");
                const uint64_t bits = MaskToWidth(GetIntegerBits(operand), operand_type.scalar.width);
                const int64_t index = bits == 0 ? int64_t{-1} : static_cast<int64_t>(std::countr_zero(bits));
                if (type.scalar.is_signed) SetValue(result_id, index);
                else SetValue(result_id, MaskToWidth(bit_cast<uint64_t>(index), type.scalar.width));
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler for FindILsb");
            }

            TransferFlags(result_id, operand_words[0]);
            break;
        }
    case 74:
        { // FindSMsb
            const Value& operand = GetValue(operand_words[0]);

            const Type& operand_type = GetTypeByResultId(operand_words[0]);
            auto find_signed_msb = [](const Value& value, uint32_t width) {
                uint64_t bits = MaskToWidth(GetIntegerBits(value), width);
                const bool negative = width != 0 && (bits & (uint64_t{1} << (width - 1))) != 0;
                if (negative)
                {
                    bits = MaskToWidth(~bits, width);
                }

                if (bits == 0)
                {
                    return int64_t{-1};
                }

                return static_cast<int64_t>(63u - std::countl_zero(bits));
            };

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                        "Operand not of vector type in GLSLExtHandler::findSMsb");
                assertmc(operand_type.kind == Type::Kind::Vector,
                        "FindSMsb operand type must be a vector");
                const Type& operand_elem_type = GetTypeByTypeId(operand_type.vector.elem_type_id);
                const Type& result_elem_type = GetTypeByTypeId(type.vector.elem_type_id);
                assertmc(operand_elem_type.kind == Type::Kind::Int,
                        "FindSMsb input elements must be integers");
                assertmc(result_elem_type.kind == Type::Kind::Int,
                        "FindSMsb result elements must be integers");

                Value result      = std::make_shared<VectorV>();
                auto  result_vec  = std::get<std::shared_ptr<VectorV>>(result);
                auto  operand_vec = std::get<std::shared_ptr<VectorV>>(operand);
                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    const int64_t index = find_signed_msb(operand_vec->elems[i], operand_elem_type.scalar.width);
                    if (result_elem_type.scalar.is_signed)
                    {
                        result_vec->elems.push_back(index);
                    }
                    else
                    {
                        result_vec->elems.push_back(
                            MaskToWidth(bit_cast<uint64_t>(index), result_elem_type.scalar.width));
                    }
                }
                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Int)
            {
                assertmc(operand_type.kind == Type::Kind::Int,
                        "FindSMsb operand must be an integer");
                const int64_t index = find_signed_msb(operand, operand_type.scalar.width);
                if (type.scalar.is_signed)
                {
                    SetValue(result_id, index);
                }
                else
                {
                    SetValue(result_id, MaskToWidth(bit_cast<uint64_t>(index), type.scalar.width));
                }
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler for FindSMsb");
            }

            TransferFlags(result_id, operand_words[0]);
            break;
        }
    case 75:
        { // FindUMsb
            const Value& operand      = GetValue(operand_words[0]);
            const Type&  operand_type = GetTypeByResultId(operand_words[0]);
            auto find_unsigned_msb = [](const Value& value, uint32_t width) {
                const uint64_t bits = MaskToWidth(GetIntegerBits(value), width);
                return bits == 0 ? int64_t{-1} : static_cast<int64_t>(63u - std::countl_zero(bits));
            };

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                        "Operand not of vector type in GLSLExtHandler::findUMsb");
                assertmc(operand_type.kind == Type::Kind::Vector,
                        "FindUMsb operand type must be a vector");
                const Type& operand_elem_type = GetTypeByTypeId(operand_type.vector.elem_type_id);
                const Type& result_elem_type  = GetTypeByTypeId(type.vector.elem_type_id);
                assertmc(operand_elem_type.kind == Type::Kind::Int,
                        "FindUMsb input elements must be integers");
                assertmc(result_elem_type.kind == Type::Kind::Int,
                        "FindUMsb result elements must be integers");

                Value result      = std::make_shared<VectorV>();
                auto  result_vec  = std::get<std::shared_ptr<VectorV>>(result);
                auto  operand_vec = std::get<std::shared_ptr<VectorV>>(operand);
                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    const int64_t index = find_unsigned_msb(operand_vec->elems[i], operand_elem_type.scalar.width);
                    if (result_elem_type.scalar.is_signed)
                    {
                        result_vec->elems.push_back(index);
                    }
                    else
                    {
                        result_vec->elems.push_back(
                            MaskToWidth(bit_cast<uint64_t>(index), result_elem_type.scalar.width));
                    }
                }
                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Int)
            {
                assertmc(operand_type.kind == Type::Kind::Int,
                        "FindUMsb operand must be an integer");
                const int64_t index = find_unsigned_msb(operand, operand_type.scalar.width);
                if (type.scalar.is_signed)
                {
                    SetValue(result_id, index);
                }
                else
                {
                    SetValue(result_id, MaskToWidth(bit_cast<uint64_t>(index), type.scalar.width));
                }
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler for FindUMsb");
            }

            TransferFlags(result_id, operand_words[0]);
            break;
        }
	    case 79:
	        { // NMin
	            const Value& x_val = GetValue(operand_words[0]);
	            const Value& y_val = GetValue(operand_words[1]);

            if (type.kind == Type::Kind::Vector)
            {
                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(x_val) &&
                            std::holds_alternative<std::shared_ptr<VectorV>>(y_val),
                        "Operands not of vector type in GLSLExtHandler::NMin");

                Value result     = std::make_shared<VectorV>();
                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

                auto x = std::get<std::shared_ptr<VectorV>>(x_val);
                auto y = std::get<std::shared_ptr<VectorV>>(y_val);

                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
                {
                    double x_d = std::get<double>(x->elems[i]);
                    double y_d = std::get<double>(y->elems[i]);

                    Value elem_result;
                    if (std::isnan(x_d))
                    {
                        elem_result = y_d;
                    }
                    else if (std::isnan(y_d))
                    {
                        elem_result = x_d;
                    }
                    else
                    {
                        elem_result = std::min(x_d, y_d);
                    }
                    result_vec->elems.push_back(elem_result);
                }

                SetValue(result_id, result_vec);
            }
            else if (type.kind == Type::Kind::Float)
            {
                double x_d = std::get<double>(x_val);
                double y_d = std::get<double>(y_val);

                Value result;
                if (std::isnan(x_d))
                {
                    result = y_d;
                }
                else if (std::isnan(y_d))
                {
                    result = x_d;
                }
                else
                {
                    result = std::min(x_d, y_d);
                }
                SetValue(result_id, result);
            }
            else
            {
                assertxc("Invalid type encountered in GLSLExtHandler");
            }

	            TransferFlags(result_id, operand_words[0]);
	            TransferFlags(result_id, operand_words[1]);
	            break;
	        }
	    case 80:
	        { // NMax
	            const Value& x_val = GetValue(operand_words[0]);
	            const Value& y_val = GetValue(operand_words[1]);

	            if (type.kind == Type::Kind::Vector)
	            {
	                assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(x_val) &&
	                            std::holds_alternative<std::shared_ptr<VectorV>>(y_val),
	                        "Operands not of vector type in GLSLExtHandler::NMax");

	                Value result     = std::make_shared<VectorV>();
	                auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

	                auto x = std::get<std::shared_ptr<VectorV>>(x_val);
	                auto y = std::get<std::shared_ptr<VectorV>>(y_val);

	                for (uint32_t i = 0; i < type.vector.elem_count; ++i)
	                {
	                    double x_d = std::get<double>(x->elems[i]);
	                    double y_d = std::get<double>(y->elems[i]);

	                    Value elem_result;
	                    if (std::isnan(x_d))
	                    {
	                        elem_result = y_d;
	                    }
	                    else if (std::isnan(y_d))
	                    {
	                        elem_result = x_d;
	                    }
	                    else
	                    {
	                        elem_result = std::max(x_d, y_d);
	                    }
	                    result_vec->elems.push_back(elem_result);
	                }

	                SetValue(result_id, result_vec);
	            }
	            else if (type.kind == Type::Kind::Float)
	            {
	                double x_d = std::get<double>(x_val);
	                double y_d = std::get<double>(y_val);

	                Value result;
	                if (std::isnan(x_d))
	                {
	                    result = y_d;
	                }
	                else if (std::isnan(y_d))
	                {
	                    result = x_d;
	                }
	                else
	                {
	                    result = std::max(x_d, y_d);
	                }
	                SetValue(result_id, result);
	            }
	            else
	            {
	                assertxc("Invalid type encountered in GLSLExtHandler");
	            }

	            TransferFlags(result_id, operand_words[0]);
	            TransferFlags(result_id, operand_words[1]);
	            break;
	        }
	    default:
	        {
	            if (verbose_)
	            {
                std::cout << "Unhandled OpExtInst GLSL set operation: " << instruction_literal
                          << std::endl;
                std::cout << "Setting output to default value, this will likely crash" << std::endl;
            }

            unsupported_opextinsts.insert(instruction_literal);
            assertxc("Unhandled OpExtInst GLSL set operation");

            SetValue(result_id, MakeDefault(type_id));
            SetIsArbitrary(result_id);
        }
    }
}

// ---------------------------------------------------------------------------
//  Type creation handlers
// ---------------------------------------------------------------------------
void SPIRVSimulator::T_Void(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpTypeVoid);

    uint32_t result_id = instruction.words[1];

    Type type;
    type.kind   = Type::Kind::Void;
    type.scalar = { 0, false };

    types_[result_id] = type;
}

void SPIRVSimulator::T_Bool(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpTypeBool);

    // We treat bools as 64 bit unsigned ints for simplicity
    uint32_t result_id = instruction.words[1];

    Type type;
    type.kind   = Type::Kind::BoolT;
    type.scalar = { 64, false };

    types_[result_id] = type;
}

void SPIRVSimulator::T_Int(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpTypeInt);

    uint32_t result_id = instruction.words[1];

    Type type;
    type.kind   = Type::Kind::Int;
    type.scalar = { instruction.words[2], (bool)instruction.words[3] };

    types_[result_id] = type;
}

void SPIRVSimulator::T_Float(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpTypeFloat);

    // We dont handle floats encoded in other formats than the default at present
    uint32_t result_id = instruction.words[1];

    assertmc(instruction.word_count <= 3,
            "Simulator only supports IEEE 754 encoded floats at present.");

    Type type;
    type.kind   = Type::Kind::Float;
    type.scalar = { instruction.words[2], false };

    types_[result_id] = type;
}

void SPIRVSimulator::T_Vector(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpTypeVector);

    uint32_t result_id = instruction.words[1];

    Type type;
    type.kind   = Type::Kind::Vector;
    type.vector = { instruction.words[2], instruction.words[3] };

    types_[result_id] = type;
}

void SPIRVSimulator::T_Matrix(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpTypeMatrix);

    uint32_t result_id = instruction.words[1];

    Type type;
    type.kind   = Type::Kind::Matrix;
    type.matrix = { instruction.words[2], instruction.words[3] };

    types_[result_id] = type;
}

void SPIRVSimulator::T_Array(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpTypeArray);

    uint32_t result_id = instruction.words[1];

    Type type;
    type.kind  = Type::Kind::Array;
    type.array = { instruction.words[2], instruction.words[3] };

    types_[result_id] = type;
}

void SPIRVSimulator::T_Struct(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpTypeStruct);

    uint32_t result_id = instruction.words[1];

    Type type;
    type.kind       = Type::Kind::Struct;
    type.structure.id = instruction.words[1];

    types_[instruction.words[1]] = type;

    std::vector<uint32_t> members;
    for (auto i = 2; i < instruction.word_count; ++i)
    {
        members.push_back(instruction.words[i]);
    }

    struct_members_[result_id] = std::move(members);
}

void SPIRVSimulator::T_Pointer(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpTypePointer);

    uint32_t result_id       = instruction.words[1];
    uint32_t storage_class   = instruction.words[2];
    uint32_t pointee_type_id = instruction.words[3];

    Type type;
    type.kind         = Type::Kind::Pointer;
    type.pointer      = { storage_class, pointee_type_id };
    types_[result_id] = type;
}

void SPIRVSimulator::T_ForwardPointer(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpTypeForwardPointer);

    // TODO: May not need this
    uint32_t pointer_type_id                    = instruction.words[1];
    uint32_t storage_class                      = instruction.words[2];
    forward_type_declarations_[pointer_type_id] = storage_class;
}

void SPIRVSimulator::T_RuntimeArray(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpTypeRuntimeArray);

    uint32_t result_id    = instruction.words[1];
    uint32_t elem_type_id = instruction.words[2];

    Type type;
    type.kind         = Type::Kind::RuntimeArray;
    type.array        = { elem_type_id, 0 };
    types_[result_id] = type;
}

void SPIRVSimulator::T_Function(const Instruction& instruction)
{
    // This info is redundant for us, so treat it as a NOP
    assert(instruction.opcode == spv::Op::OpTypeFunction);
}

void SPIRVSimulator::T_Image(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpTypeImage);

    uint32_t result_id       = instruction.words[1];
    uint32_t sampled_type_id = instruction.words[2];
    uint32_t dim             = instruction.words[3];
    uint32_t depth           = instruction.words[4];
    uint32_t arrayed         = instruction.words[5];
    uint32_t multisampled    = instruction.words[6];
    uint32_t sampled         = instruction.words[7];
    uint32_t image_format    = instruction.words[8];

    // uint32_t access_qualifier = spv::AccessQualifier::AccessQualifierMax;
    // if (instruction.word_count == 10)
    // {
    //     access_qualifier = instruction.words[9];
    // }

    Type type;
    type.kind         = Type::Kind::Image;
    type.image        = { sampled_type_id, dim, depth, arrayed, multisampled, sampled, image_format };
    types_[result_id] = type;
}

void SPIRVSimulator::T_Sampler(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpTypeSampler);

    uint32_t result_id = instruction.words[1];

    Type type;
    type.kind         = Type::Kind::Sampler;
    types_[result_id] = type;
}

void SPIRVSimulator::T_SampledImage(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpTypeSampledImage);

    uint32_t result_id     = instruction.words[1];
    uint32_t image_type_id = instruction.words[2];

    Type type;
    type.kind          = Type::Kind::SampledImage;
    type.sampled_image = { image_type_id };
    types_[result_id]  = type;
}

void SPIRVSimulator::T_Opaque(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpTypeOpaque);

    uint32_t result_id    = instruction.words[1];
    uint32_t name_literal = instruction.words[2];

    Type type;
    type.kind         = Type::Kind::Opaque;
    type.opaque       = { name_literal };
    types_[result_id] = type;
}

void SPIRVSimulator::T_NamedBarrier(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpTypeNamedBarrier);

    uint32_t result_id = instruction.words[1];

    Type type;
    type.kind         = Type::Kind::NamedBarrier;
    types_[result_id] = type;
}

void SPIRVSimulator::T_AccelerationStructureKHR(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpTypeAccelerationStructureKHR);

    uint32_t result_id = instruction.words[1];

    Type type;
    type.kind         = Type::Kind::AccelerationStructureKHR;
    types_[result_id] = type;
}

void SPIRVSimulator::T_RayQueryKHR(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpTypeRayQueryKHR);

    uint32_t result_id = instruction.words[1];

    Type type;
    type.kind         = Type::Kind::RayQueryKHR;
    types_[result_id] = type;
}

void SPIRVSimulator::T_CooperativeMatrixKHR(const Instruction& instruction)
{
    /*
    Result:
    Component Type: Scalar numerical type
    Scope:          Const instruction with scalar 32-bit integer type
    Rows:           Const instruction with scalar 32-bit integer type
    Columns:        Const instruction with scalar 32-bit integer type
    Use:            Const instruction with scalar 32-bit integer type corresponding
                    to cooperative matrix use
    */

    assert(instruction.opcode == spv::Op::OpTypeCooperativeMatrixKHR);

    uint32_t result_id         = instruction.words[1];
    uint32_t component_type_id = instruction.words[2];
    uint32_t scope_id          = instruction.words[3];
    uint32_t row_count_id           = instruction.words[4];
    uint32_t col_count_id           = instruction.words[5];
    uint32_t use_id            = instruction.words[6];

    Type type;
    type.kind         = Type::Kind::CooperativeMatrixKHR;
    type.coopMatrix   = {.component_type_id = component_type_id,
                         .scope_id          = scope_id,
                         .row_count_id           = row_count_id,
                         .col_count_id           = col_count_id,
                         .use_id            = use_id};
    types_[result_id] = type;
}

void SPIRVSimulator::T_TensorARM(const Instruction& instruction)
{
    // Tensors can only be passed to the shader in the form of a tensor view
    // through a binding. Therefore, they should be handled similarly to buffer views.
    // Furthermore, tensors may only contain scalars and due to that are considered
    // exclusively arbitrary data.
    assert(instruction.opcode == spv::Op::OpTypeTensorARM);
    assertm(instruction.word_count >= 3, "OpTypeTensorARM requires at least 3 arguments");

    uint32_t result_id    = instruction.words[1];
    uint32_t elem_type_id = instruction.words[2];

    std::optional<uint32_t> rank_id;
    if (instruction.word_count >= 4)
    {
        rank_id = instruction.words[3];
    }

    std::optional<uint32_t> shape_id;
    if (instruction.word_count >= 5)
    {
        shape_id = instruction.words[4];
    }

    Type type;
    type.kind = Type::Kind::TensorARM;
    type.tensor = {elem_type_id, rank_id, shape_id};
    types_[result_id] = type;
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::T_GraphARM(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpTypeGraphARM);

    uint32_t result_id  = instruction.words[1];
    uint32_t num_inputs = instruction.words[2];

    Type type;
    type.kind = Type::Kind::GraphARM;
    type.graph = {
        .numInputs = num_inputs,
    };
    types_[result_id] = type;
}

// ---------------------------------------------------------------------------
//  Oparation implementations
// ---------------------------------------------------------------------------

void SPIRVSimulator::Op_EntryPoint(const Instruction& instruction)
{
    // We handle these during init/parsing
    assert(instruction.opcode == spv::Op::OpEntryPoint);
}

void SPIRVSimulator::Op_ExtInstImport(const Instruction& instruction)
{
    /*
    OpExtInstImport

    Import an extended set of instructions. It can be later referenced by the Result <id>.

    Name is the extended instruction-set’s name string. Before version 1.6, there must be an external specification
    defining the semantics for this extended instruction set. Starting with version 1.6, if Name starts with
    "NonSemantic.", including the period that separates the namespace "NonSemantic" from the rest of the name, it is
    encouraged for a specification to exist on the SPIR-V Registry, but it is not required.

    Starting with version 1.6, an extended instruction-set name which is prefixed with "NonSemantic." is guaranteed to
    contain only non-semantic instructions, and all OpExtInst instructions referencing this set can be ignored. All
    instructions within such a set must have only <id> operands; no literals. When literals are needed, then the Result
    <id> from an OpConstant or OpString instruction is referenced as appropriate. Result <id>s from these non-semantic
    instruction-set instructions must be used only in other non-semantic instructions.

    See Extended Instruction Sets for more information.
    */
    assert(instruction.opcode == spv::Op::OpExtInstImport);

    uint32_t result_id = instruction.words[1];
    // SPIR-V string literals are UTF-8 encoded, so basic c++ string functionality can be used to decode them
    extended_imports_[result_id] = std::string((char*)(&instruction.words[2]), (instruction.word_count - 2) * 4);
}

void SPIRVSimulator::Op_String(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpString);

    uint32_t result_id = instruction.words[1];
    string_literals_[result_id] = read_instruction_literal(instruction, 2);
}

const std::byte* SPIRVSimulator::FindSpecializationOverrideData(uint32_t spec_id) const
{
    const auto override_it = simulation_data_->specialization_constant_offsets.find(spec_id);
    if (override_it == simulation_data_->specialization_constant_offsets.end())
    {
        return nullptr;
    }

    assertmc(simulation_data_->specialization_constants != nullptr,
             "SPIRV simulator: Specialization override has no data block");
    // TODO: Validate this offset against the specialization_constants data size once SimulationData exposes it.
    return static_cast<const std::byte*>(simulation_data_->specialization_constants) + override_it->second;
}

void SPIRVSimulator::Op_Constant(const Instruction& instruction)
{
    /*
    OpConstant

    Declare a new integer-type or floating-point-type scalar constant.

    Result Type must be a scalar integer type or floating-point type.

    Value is the bit pattern for the constant. Types 32 bits wide or smaller take one word.

    Larger types take multiple words, with low-order words appearing first.
    */
    assert(instruction.opcode == spv::Op::OpConstant || instruction.opcode == spv::Op::OpSpecConstant);

    uint32_t    type_id   = instruction.words[1];
    uint32_t    result_id = instruction.words[2];
    const Type& type      = GetTypeByTypeId(type_id);

    assertmc((type.kind == Type::Kind::Int) || (type.kind == Type::Kind::Float),
            "Constant type unsupported");

    if (HasDecorator(result_id, spv::Decoration::DecorationSpecId))
    {
        uint32_t spec_id = GetDecoratorLiteral(result_id, spv::Decoration::DecorationSpecId);
        if (const std::byte* raw_spec_const_data = FindSpecializationOverrideData(spec_id))
        {
            std::vector<uint32_t> buffer_data;
            ReadWords(raw_spec_const_data, type_id, buffer_data);

            const uint32_t* buffer_pointer = buffer_data.data();
            SetValue(result_id, MakeScalar(type_id, buffer_pointer));
        }
        else
        {
            // The simulator consumes a fully specialized Vulkan pipeline stage,
            // not an intermediate partially specialized SPIR-V module. When the
            // pipeline has no external override for this SpecId, Vulkan selects
            // the SPIR-V default as the exact effective constant value. A generic
            // partial-specialization uncertainty model is outside this contract.
            if (verbose_)
            {
                std::cout << execIndent << "No external specialization override for SpecId: " << spec_id
                          << " (result_id: " << result_id << "), using SPIR-V default" << std::endl;
            }
            const uint32_t* buffer_pointer = instruction.words.subspan(3).data();
            SetValue(result_id, MakeScalar(type_id, buffer_pointer));
        }
    }
    else
    {
        const uint32_t* buffer_pointer = instruction.words.subspan(3).data();
        SetValue(result_id, MakeScalar(type_id, buffer_pointer));
    }

    SetConstantInvocationDependence(result_id);
}

void SPIRVSimulator::Op_ConstantComposite(const Instruction& instruction)
{
    /*
    OpConstantComposite

    Declare a new composite constant.

    Result Type must be a composite type, whose top-level members/elements/components/columns have the same type as the
    types of the Constituents. The ordering must be the same between the top-level types in Result Type and the
    Constituents.

    Constituents become members of a structure, or elements of an array, or components of a vector, or columns of a
    matrix. There must be exactly one Constituent for each top-level member/element/component/column of the result. The
    Constituents must appear in the order needed by the definition of the Result Type. The Constituents must all be
    <id>s of non-specialization constant-instruction declarations or an OpUndef.
    */
    assert(instruction.opcode == spv::Op::OpConstantComposite ||
           instruction.opcode == spv::Op::OpSpecConstantComposite);
    Op_CompositeConstruct(instruction);
}

void SPIRVSimulator::Op_CompositeConstruct(const Instruction& instruction)
{
    /*
    OpCompositeConstruct

    Construct a new composite object from a set of constituent objects.

    Result Type must be a composite type, whose top-level members/elements/components/columns have the same
    type as the types of the operands, with one exception.

    The exception is that for constructing a vector, the operands may also be vectors with the same component
    type as the Result Type component type.

    If constructing a vector, the total number of components in all the operands must equal
    the number of components in Result Type.

    Constituents become members of a structure, or elements of an array, or components of a vector, or columnsof a
    matrix. There must be exactly one Constituent for each top-level member/element/component/column of the result,with
    one exception.

    The exception is that for constructing a vector, a contiguous subset of the scalars consumed can be represented by
    a vector operand instead.

    The Constituents must appear in the order needed by the definition of the type of the result.
    If constructing a vector, there must be at least two Constituent operands.

    */
    assert(instruction.opcode == spv::Op::OpCompositeConstruct || instruction.opcode == spv::Op::OpConstantComposite ||
           instruction.opcode == spv::Op::OpSpecConstantComposite);

    // Composite: An aggregate (structure or an array), a matrix, or a vector.
    uint32_t    type_id   = instruction.words[1];
    uint32_t    result_id = instruction.words[2];
    const Type& type      = GetTypeByTypeId(type_id);

    bool is_arbitrary = false;

    uint64_t value_meta = 0;

    if (type.kind == Type::Kind::Vector)
    {
        auto vec = std::make_shared<VectorV>();
        vec->elems.reserve(type.vector.elem_count);

        std::vector<DenseValueRangeInfo> component_ranges;
        component_ranges.reserve(type.vector.elem_count);

        std::vector<InvocationDependence> component_dependence;
        component_dependence.reserve(type.vector.elem_count);

        for (uint32_t i = 3; i < instruction.word_count; ++i)
        {
            const uint32_t operand_id = instruction.words[i];
            const Value& component_value = GetValue(operand_id);
            const Type& component_type = GetTypeByResultId(operand_id);
            const ValueMetadata& src_meta = value_meta_[operand_id];
            ExtractFlags(operand_id, value_meta);

            if (std::holds_alternative<std::shared_ptr<VectorV>>(component_value))
            {
                std::shared_ptr<VectorV> component_vector = std::get<std::shared_ptr<VectorV>>(component_value);
                assert(component_type.kind == Type::Kind::Vector);
                assert(component_vector->elems.size() == component_type.vector.elem_count);

                for (uint32_t c = 0; c < component_type.vector.elem_count; ++c)
                {
                    vec->elems.push_back(component_vector->elems[c]);

                    if (c < src_meta.component_ranges.size())
                    {
                        component_ranges.push_back(src_meta.component_ranges[c]);
                    }
                    else
                    {
                        component_ranges.push_back(DenseValueRangeInfo{});
                    }

                    component_dependence.push_back(GetDirectComponentInvocationDependence(src_meta, c));
                }
            }
            else
            {
                vec->elems.push_back(component_value);
                if (src_meta.value_range.valid)
                {
                    component_ranges.push_back(src_meta.value_range);
                }
                else
                {
                    component_ranges.push_back(DenseValueRangeInfo{});
                }
                component_dependence.push_back(src_meta.invocation_dependence);
            }
        }

        SetValue(result_id, vec);
        ValueMetadata& result_meta = value_meta_[result_id];
        result_meta.component_ranges = std::move(component_ranges);
        result_meta.component_invocation_dependence = std::move(component_dependence);
        result_meta.invocation_dependence = SummarizeInvocationDependence(result_meta.component_invocation_dependence);
    }
    else if (type.kind == Type::Kind::Matrix)
    {
        auto matrix = std::make_shared<MatrixV>();
        matrix->cols.reserve(instruction.word_count - 3);

        std::vector<InvocationDependence> component_dependence;
        component_dependence.reserve(type.matrix.col_count);

        std::vector<SubobjectInvocationDependenceEntry> subobject_dependence;

        const Type& column_type = GetTypeByTypeId(type.matrix.col_type_id);

        for (auto i = 3; i < instruction.word_count; ++i)
        {
            const uint32_t column_id = instruction.words[i];
            const uint32_t column_index = i - 3;
            const ValueMetadata& column_meta = value_meta_[column_id];

            ExtractFlags(column_id, value_meta);
            matrix->cols.push_back(GetValue(column_id));
            // A column's top-level summary is authoritative for that direct component.
            component_dependence.push_back(column_meta.invocation_dependence);

            for (uint32_t row = 0; row < column_type.vector.elem_count; ++row)
            {
                const InvocationDependence row_dependence = GetDirectComponentInvocationDependence(column_meta, row);
                subobject_dependence.push_back(SubobjectInvocationDependenceEntry{ { column_index, row }, row_dependence });
            }
        }

        SetValue(result_id, matrix);
        ValueMetadata& result_meta = value_meta_[result_id];
        result_meta.component_invocation_dependence = std::move(component_dependence);
        result_meta.subobject_invocation_dependence = std::move(subobject_dependence);
        result_meta.invocation_dependence = SummarizeInvocationDependence(result_meta.component_invocation_dependence);
    }
    else if (type.kind == Type::Kind::CooperativeMatrixKHR)
    {
        auto matrix = std::make_shared<MatrixV>();

        if (instruction.word_count == 4)
        {
            const Value& constituent = GetValue(instruction.words[3]);
            ExtractFlags(instruction.words[3], value_meta);

            if (!std::holds_alternative<std::shared_ptr<VectorV>>(constituent) &&
                !std::holds_alternative<std::shared_ptr<MatrixV>>(constituent) &&
                !std::holds_alternative<std::shared_ptr<AggregateV>>(constituent))
            {
                const uint32_t col_count = static_cast<uint32_t>(std::get<uint64_t>(GetValue(type.coopMatrix.col_count_id)));
                const uint32_t row_count = static_cast<uint32_t>(std::get<uint64_t>(GetValue(type.coopMatrix.row_count_id)));

                matrix->cols.reserve(col_count);
                for (uint32_t col = 0; col < col_count; ++col)
                {
                    auto column = std::make_shared<VectorV>();
                    column->elems.reserve(row_count);
                    for (uint32_t row = 0; row < row_count; ++row)
                    {
                        column->elems.push_back(constituent);
                    }
                    matrix->cols.push_back(column);
                }

                SetValue(result_id, matrix);
                SetFlags(result_id, value_meta);
                return;
            }
        }

        for (auto i = 3; i < instruction.word_count; ++i)
        {
            ExtractFlags(instruction.words[i], value_meta);
            matrix->cols.push_back(GetValue(instruction.words[i]));
        }

        SetValue(result_id, matrix);
    }
    else if (type.kind == Type::Kind::Struct || type.kind == Type::Kind::Array || type.kind == Type::Kind::RuntimeArray)
    {
        auto aggregate = std::make_shared<AggregateV>();
        aggregate->elems.reserve(instruction.word_count - 3);

        std::vector<SubobjectScalarRangeEntry> subobject_scalar_ranges;

        std::vector<InvocationDependence> component_dependence;
        component_dependence.reserve(instruction.word_count - 3);

        std::vector<SubobjectInvocationDependenceEntry> subobject_dependence;

        for (uint32_t i = 3; i < instruction.word_count; ++i)
        {
            const uint32_t operand_id = instruction.words[i];
            const uint32_t member_index = i - 3;
            const ValueMetadata& src_meta = value_meta_[operand_id];

            ExtractFlags(operand_id, value_meta);
            aggregate->elems.push_back(GetValue(operand_id));
            AppendSubobjectScalarRangesFromValue(
                subobject_scalar_ranges, std::vector<uint32_t>{ member_index }, operand_id);
            // An operand's top-level summary is authoritative for that direct component.
            component_dependence.push_back(src_meta.invocation_dependence);
            AppendSubobjectInvocationDependenceFromValue(
                subobject_dependence, std::vector<uint32_t>{ member_index }, operand_id);
        }

        SetValue(result_id, aggregate);
        ValueMetadata& result_meta = value_meta_[result_id];
        result_meta.subobject_scalar_ranges = std::move(subobject_scalar_ranges);
        result_meta.component_invocation_dependence = std::move(component_dependence);
        result_meta.subobject_invocation_dependence = std::move(subobject_dependence);
        result_meta.invocation_dependence = SummarizeInvocationDependence(result_meta.component_invocation_dependence);
    }
    else if (type.kind == Type::Kind::TensorARM)
    {
        SetValue(result_id, MakeDefault(type_id));
        SetIsArbitrary(result_id);
    }
    else
    {
        assertxc("CompositeConstruct not implemented yet for type");
    }

    TransferFlags(result_id, value_meta);
}

void SPIRVSimulator::Op_Variable(const Instruction& instruction)
{
    /*
    OpVariable

    Allocate an object in memory, resulting in a pointer to it, which can be used with OpLoad and OpStore.

    Result Type must be an OpTypePointer. Its Type operand is the type of object in memory.
    Storage Class is the Storage Class of the memory holding the object. It must not be Generic.
    It must be the same as the Storage Class operand of the Result Type.

    If Storage Class is Function, the memory is allocated on execution of the instruction for the current invocation for
    each dynamic instance of the function. The current invocation’s memory is deallocated when it executes any function
    termination instruction of the dynamic instance of the function it was allocated by.

    Initializer is optional. If Initializer is present, it will be the initial value of the variable’s memory content.
    Initializer must be an <id> from a constant instruction or a global (module scope) OpVariable instruction.
    Initializer must have the same type as the type pointed to by Result Type.
    */
    assert(instruction.opcode == spv::Op::OpVariable);

    uint32_t type_id       = instruction.words[1];
    uint32_t result_id     = instruction.words[2];
    uint32_t storage_class = instruction.words[3];

    const Type& type = GetTypeByTypeId(type_id);

    assertmc(type.kind == Type::Kind::Pointer, "Op_Variable must only be used to create pointer types");

    PointerV new_pointer{ 0, 0, type_id, result_id, storage_class, {} };

    uint64_t pointee_flags = 0;
    uint64_t pointer_flags = SPS_FLAG_IS_ARBITRARY;

    if (type.pointer.storage_class == spv::StorageClass::StorageClassPushConstant)
    {
        const std::byte* external_pointer = static_cast<const std::byte*>(simulation_data_->push_constants);
        new_pointer.pointer_handle        = bit_cast<uint64_t>(simulation_data_->push_constants);

        // If the pointer itself is uninitialized, mark it and the pointee
        if (!external_pointer) {
            // An uninitialized push constant is legal if the shader never accesses it.
            // Defer reporting until a load, as for uninitialized descriptor bindings.
            if (verbose_)
            {
                std::cout << "WARNING: Push constant buffer is not set. This may be valid behaviour if it is not accessed." << std::endl;
            }
            pointee_flags |= SPS_FLAG_UNINITIALIZED | SPS_FLAG_IS_ARBITRARY;
            pointer_flags |= SPS_FLAG_UNINITIALIZED;
        }
    }
    else if (type.pointer.storage_class == spv::StorageClass::StorageClassUniform ||
             type.pointer.storage_class == spv::StorageClass::StorageClassUniformConstant ||
             type.pointer.storage_class == spv::StorageClass::StorageClassStorageBuffer)
    {
        assertmc(HasDecorator(result_id, spv::Decoration::DecorationDescriptorSet),
                "OpVariable called with result_id that lacks the DescriptorSet decoration, but the "
                "storage class requires it");
        assertmc(HasDecorator(result_id, spv::Decoration::DecorationBinding),
                "OpVariable called with result_id that lacks the Binding decoration, but the storage "
                "class requires it");

        uint32_t descriptor_set = GetDecoratorLiteral(result_id, spv::Decoration::DecorationDescriptorSet);
        uint32_t binding        = GetDecoratorLiteral(result_id, spv::Decoration::DecorationBinding);

        const std::byte* external_pointer = nullptr;

        if (simulation_data_->bindings.find(descriptor_set) != simulation_data_->bindings.end())
        {
            if (simulation_data_->bindings.at(descriptor_set).find(binding) != simulation_data_->bindings.at(descriptor_set).end())
            {
                external_pointer = static_cast<std::byte*>(simulation_data_->bindings.at(descriptor_set).at(binding));
            }
        }

        new_pointer.pointer_handle = external_pointer ? bit_cast<uint64_t>(external_pointer) : 0;

        // If the pointer itself is uninitialized, mark it and the pointee
        if (!external_pointer)
        {
            // Uninitialized bindings may be well defined and legal, so dont raise any errors yet
            if (verbose_)
            {
                std::cout << "WARNING: Descriptor set: " << descriptor_set << ", binding: " << binding << " is not set. This may be valid behaviour if it is not accessed." << std::endl;
            }
            pointee_flags |= SPS_FLAG_UNINITIALIZED | SPS_FLAG_IS_ARBITRARY | SPS_FLAG_IS_UNINITIALIZED_BINDING;
            pointer_flags |= SPS_FLAG_UNINITIALIZED;
        }
        else
        {
            if (PointerIsDescriptorBuffer(static_cast<const void*>(external_pointer), 0))
            {
                // This pointer points to a descriptor buffer
                pointee_flags |= SPS_FLAG_IS_DESCRIPTOR_BUFFER;
            }
        }
    }
    else if (type.pointer.storage_class == spv::StorageClass::StorageClassPhysicalStorageBuffer)
    {
        // This is illegal
        assertxc("Op_Variable must not be used to create pointer types with the PhysicalStorageBuffer "
                "storage class");
    }
    else if (type.pointer.storage_class == spv::StorageClass::StorageClassFunction ||
             type.pointer.storage_class == spv::StorageClass::StorageClassWorkgroup ||
             type.pointer.storage_class == spv::StorageClass::StorageClassTaskPayloadWorkgroupEXT ||
             type.pointer.storage_class == spv::StorageClass::StorageClassPrivate)
    {
        // TODO: Check init data if it is a candidate? Probably not needed/relevant
        if (instruction.word_count >= 5)
        {
            new_pointer.pointer_handle = HeapAllocate(type.pointer.storage_class, GetValue(instruction.words[4]));
        }
        else
        {
            new_pointer.pointer_handle =
                HeapAllocate(type.pointer.storage_class, MakeDefault(type.pointer.pointee_type_id));
        }
    }
    else if (type.pointer.storage_class == spv::StorageClass::StorageClassInput ||
             type.pointer.storage_class == spv::StorageClass::StorageClassOutput)
    {
        pointee_flags |= SPS_FLAG_UNINITIALIZED | SPS_FLAG_IS_ARBITRARY;
        new_pointer.pointer_handle =
                HeapAllocate(type.pointer.storage_class, MakeDefault(type.pointer.pointee_type_id));

        if (HasDecorator(result_id, spv::Decoration::DecorationBuiltIn))
        {
            pointee_flags |= SPS_FLAG_THREAD_SPECIFIC;
        }
        else if (type.pointer.pointee_type_id != 0 && GetTypeByTypeId(type.pointer.pointee_type_id).kind == Type::Kind::Struct)
        {
            const auto& members = struct_members_.at(type.pointer.pointee_type_id);
            for (uint32_t member_index = 0; member_index < members.size(); ++member_index)
            {
                if (HasDecorator(type.pointer.pointee_type_id, member_index, spv::Decoration::DecorationBuiltIn))
                {
                    pointee_flags |= SPS_FLAG_THREAD_SPECIFIC;
                    break;
                }
            }
        }
    }
    else if (type.pointer.storage_class == spv::StorageClass::StorageClassRayPayloadKHR ||
             type.pointer.storage_class == spv::StorageClass::StorageClassIncomingRayPayloadKHR ||
             type.pointer.storage_class == spv::StorageClass::StorageClassHitAttributeKHR ||
             type.pointer.storage_class == spv::StorageClass::StorageClassCallableDataKHR ||
             type.pointer.storage_class == spv::StorageClass::StorageClassIncomingCallableDataKHR ||
             type.pointer.storage_class == spv::StorageClass::StorageClassShaderRecordBufferKHR)
    {
        pointee_flags |= SPS_FLAG_UNINITIALIZED | SPS_FLAG_IS_ARBITRARY | SPS_FLAG_THREAD_SPECIFIC;
        new_pointer.pointer_handle =
                HeapAllocate(type.pointer.storage_class, MakeDefault(type.pointer.pointee_type_id));
    }
    else
    {
        assertxc("Unhandled Op_Variable storage class, add support to continue");
    }

    const Type& pointee_type = GetTypeByTypeId(type.pointer.pointee_type_id);
    if ((pointee_type.kind == Type::Kind::Pointer) &&
        (pointee_type.pointer.storage_class == spv::StorageClass::StorageClassPhysicalStorageBuffer))
    {
        // This pointer points to a physical storage buffer pointer
        // This is the easy case where we can extract the location of the physical
        // pointer from this pointer's offsets and storage class
        const std::optional<Value> ppointer_value = ReadPointer(new_pointer);
        if (!ppointer_value)
        {
            return;
        }
        PointerV ppointer = std::get<PointerV>(*ppointer_value);
        pointers_to_physical_address_pointers_.push_back(std::pair<PointerV, PointerV>{ new_pointer, ppointer });
        pointee_flags |= SPS_FLAG_IS_PBUFFER_PTR;
    }

    SetValue(result_id, new_pointer);
    if (type.pointer.storage_class == spv::StorageClass::StorageClassPushConstant)
    {
        value_meta_[result_id].invocation_dependence = InvocationDependence::Invariant;
    }
    SetFlags(result_id, pointer_flags);
    SetFlagsPointee(result_id, pointee_flags);
}

void SPIRVSimulator::Op_ImageTexelPointer(const Instruction& instruction)
{
    /*
    OpImageTexelPointer

    Form a pointer to a texel of an image. Use of such a pointer is limited to atomic operations.
    Result Type must be an OpTypePointer whose Storage Class operand is Image.
    Its Type operand must be a scalar numerical type or OpTypeVoid.

    Image must have a type of OpTypePointer with Type OpTypeImage.
    The Sampled Type of the type of Image must be the same as the Type pointed to by Result Type. The Dim operand of
    Type must not be SubpassData.

    Coordinate and Sample specify which texel and sample within the image to form a pointer to.

    Coordinate must be a scalar or vector of integer type. It must have the number of components specified below,
    given the following Arrayed and Dim operands of the type of the OpTypeImage.

    If Arrayed is 0:
    1D: scalar
    2D: 2 components
    3D: 3 components
    Cube: 3 components
    Rect: 2 components
    Buffer: scalar

    If Arrayed is 1:
    1D: 2 components
    2D: 3 components
    Cube: 3 components; the face and layer combine into the 3rd component, layer_face,
    such that face is layer_face % 6 and layer is floor(layer_face / 6)

    Sample must be an integer type scalar. It specifies which sample to select at the given coordinate.
    Behavior is undefined unless it is a valid <id> for the value 0 when the OpTypeImage has MS of 0.
    */
    assert(instruction.opcode == spv::Op::OpImageTexelPointer);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t image_id  = instruction.words[3];
    uint32_t coord_id  = instruction.words[4];
    uint32_t sample_id = instruction.words[5];

    const Type& type = GetTypeByTypeId(type_id);

    assertmc(type.kind == Type::Kind::Pointer,
            "Op_ImageTexelPointer must only be used to create pointer types");
    assertmc(type.pointer.storage_class == spv::StorageClass::StorageClassImage,
            "Op_ImageTexelPointer must only be used to create pointer types");

    Value    init = MakeDefault(type.pointer.pointee_type_id);
    PointerV new_pointer{
        HeapAllocate(spv::StorageClass::StorageClassImage, init),
        SPS_FLAG_IS_ARBITRARY | SPS_FLAG_UNINITIALIZED,
        type_id,
        result_id,
        spv::StorageClass::StorageClassImage,
        {}};

    SetValue(result_id, new_pointer);

    // All pointers are arbitrary
    SetFlags(result_id, SPS_FLAG_IS_ARBITRARY);
}

void SPIRVSimulator::Op_Load(const Instruction& instruction)
{
    /*
    OpLoad

    Load through a pointer.

    Result Type is the type of the loaded object. It must be a type with fixed size; i.e., it must not be, nor include,
    any OpTypeRuntimeArray types.

    Pointer is the pointer to load through.
    Its type must be an OpTypePointer whose Type operand is the same as Result Type.

    If present, any Memory Operands must begin with a memory operand literal.
    If not present, it is the same as specifying the memory operand None.
    */
    assert(instruction.opcode == spv::Op::OpLoad);

    uint32_t type_id    = instruction.words[1];
    uint32_t result_id  = instruction.words[2];
    uint32_t pointer_id = instruction.words[3];

    const PointerV& pointer = std::get<PointerV>(GetValue(pointer_id));

    const bool is_builtin_load = TrySetBuiltinValueAndMetadata(result_id, pointer, type_id);
    if (!is_builtin_load)
    {
        // TODO: Compare pointer with candidates here and track
        const std::optional<Value> pointee_value = ReadPointer(pointer);
        if (!pointee_value)
        {
            return;
        }
        SetValue(result_id, *pointee_value);
    }

    if (!is_builtin_load &&
        (pointer.storage_class == spv::StorageClass::StorageClassPushConstant ||
         pointer.storage_class == spv::StorageClass::StorageClassUniform ||
         pointer.storage_class == spv::StorageClass::StorageClassUniformConstant ||
         pointer.storage_class == spv::StorageClass::StorageClassStorageBuffer ||
         pointer.storage_class == spv::StorageClass::StorageClassPhysicalStorageBuffer))
    {
        ValueMetadata& result_meta = value_meta_[result_id];
        result_meta.elementwise_relation = {};

        // Address dependence is independent of whether the optional
        // elementwise source allocation and class lookup below succeed.
        FinalizeExternalLoadInvocationDependence(result_id, pointer_id);

        const StridedElementSpan& load_slots = value_meta_[pointer_id].strided_element_span;
        if (load_slots.valid)
        {
            // AccessChain already proved the whole-element layout, backing, and bounds represented by this span.
            if (TryCreateLazyElementwiseSource(result_id, load_slots))
            {
                if (memory_flag_tracker_ != nullptr)
                {
                    const StridedElementSpan& source_slots = result_meta.elementwise_relation.source->slots;
                    const auto class_view = memory_flag_tracker_->queryUniformDerivedClassView(
                        source_slots.first_address,
                        source_slots.byte_stride,
                        source_slots.count,
                        source_slots.element_size);
                    if (class_view)
                    {
                        result_meta.elementwise_relation.uniform_derived_class_view = *class_view;
                        SetFlags(result_id, memory_flag_tracker_->query(*class_view));
                    }
                }
            }
            else
            {
                // Concrete execution remains valid when the optional full-dispatch relation cannot be allocated.
                result_meta.elementwise_relation = {};
            }
        }
    }

    // Restore non-flag metadata from the most recent internal-memory store in
    // the current representative execution, projecting aggregate metadata
    // when this load selects a stored subobject.
    if (pointer.storage_class == spv::StorageClass::StorageClassFunction ||
        pointer.storage_class == spv::StorageClass::StorageClassPrivate ||
        pointer.storage_class == spv::StorageClass::StorageClassWorkgroup ||
        pointer.storage_class == spv::StorageClass::StorageClassTaskPayloadWorkgroupEXT)
    {
        StoredValueRecord store_record;
        if (TryFindReachingStoreForPointer(pointer, pointer_id, store_record))
        {
            std::vector<uint32_t> suffix_path;
            if (TryComputeProjectionPath(store_record.target_pointer, pointer, suffix_path))
            {
                if (suffix_path.empty())
                {
                    ValueMetadata& meta = value_meta_[result_id];
                    meta.value_range = store_record.stored_meta.value_range;
                    meta.component_ranges = store_record.stored_meta.component_ranges;
                    meta.subobject_scalar_ranges = store_record.stored_meta.subobject_scalar_ranges;
                    meta.address_range_valid = store_record.stored_meta.address_range_valid;
                    meta.address_range_min = store_record.stored_meta.address_range_min;
                    meta.address_range_max = store_record.stored_meta.address_range_max;
                    meta.address_range_stride = store_record.stored_meta.address_range_stride;
                    meta.address_element_size = store_record.stored_meta.address_element_size;

                    meta.invocation_dependence = store_record.stored_meta.invocation_dependence;
                    meta.component_invocation_dependence = store_record.stored_meta.component_invocation_dependence;
                    meta.subobject_invocation_dependence = store_record.stored_meta.subobject_invocation_dependence;

                    // Function and Private storage preserve the same
                    // invocation-to-value mapping for an exact whole-object
                    // store/load pair. Shared storage classes require a
                    // writer/reader mapping proof and remain unsupported.
                    if (pointer.storage_class == spv::StorageClass::StorageClassFunction ||
                        pointer.storage_class == spv::StorageClass::StorageClassPrivate)
                    {
                        meta.strided_element_span = store_record.stored_meta.strided_element_span;
                        meta.elementwise_relation = store_record.stored_meta.elementwise_relation;
                    }
                }
                else
                {
                    // TODO: Support Function/Private subobject sources by projecting stored_meta.elementwise_relation
                    // through this suffix_path with TryProjectAggregateSubobjectElementwiseSource(). The existing
                    // range and invocation-dependence projections below do not establish an ElementwiseSource.
                    TryProjectAggregateSubobjectValueRange(result_id,
                                                           store_record.stored_meta.component_ranges,
                                                           store_record.stored_meta.subobject_scalar_ranges,
                                                           suffix_path);

                    ValueMetadata stored_value_meta;
                    stored_value_meta.invocation_dependence = store_record.stored_meta.invocation_dependence;
                    stored_value_meta.component_invocation_dependence = store_record.stored_meta.component_invocation_dependence;
                    stored_value_meta.subobject_invocation_dependence = store_record.stored_meta.subobject_invocation_dependence;
                    ProjectAggregateSubobjectInvocationDependence(result_id, stored_value_meta, suffix_path);
                }
            }
        }
    }

    if (memory_flag_tracker_ &&
        pointer.storage_class != spv::StorageClass::StorageClassFunction &&
        pointer.storage_class != spv::StorageClass::StorageClassImage)
    {
        std::pair<std::byte*, uint64_t> resolved_pointer = ResolvePointerV(pointer);
        uint64_t source_addr = bit_cast<uint64_t>(resolved_pointer.first) + resolved_pointer.second;
        if (source_addr != 0)
        {
            auto flags = memory_flag_tracker_->query(source_addr);
            if (flags && (*flags & SPS_FLAG_IS_PBUFFER_PTR))
            {
                SetHoldsPbufferPtr(result_id);
            }
        }
    }

    if (!is_builtin_load &&
        (pointer.storage_class == spv::StorageClass::StorageClassInput ||
         pointer.storage_class == spv::StorageClass::StorageClassOutput))
    {
        SetIsArbitrary(result_id);
    }

    if (!is_builtin_load)
    {
        TransferFlagsFromPointee(result_id, pointer);
    }
}

void SPIRVSimulator::Op_CopyObject(const Instruction& instruction)
{
    /*
    OpCopyObject

    Make a copy of Operand. There are no pointer dereferences involved.

    Result Type must equal Operand type. Result Type can be any type except OpTypeVoid.
    */
    assert(instruction.opcode == spv::Op::OpCopyObject);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t object_id = instruction.words[3];

    const Type& type = GetTypeByTypeId(type_id);
    const Type& object_type = GetTypeByResultId(object_id);

    assertmc(type.kind == object_type.kind,
            "OpCopyObject result type does not match object type");

    SetValue(result_id, CopyValue(GetValue(object_id)));
    TransferFlags(result_id, object_id);
    CopyNonFlagValueMetadata(result_id, object_id);
    CopyInvocationDependenceMetadata(result_id, object_id);
    CopyWholeObjectStridedElementSpan(result_id, object_id);
    CopyWholeObjectElementwiseRelation(result_id, object_id);

    bool changed_trace_state = false;
    auto stored_it = values_stored_.find(object_id);
    if (stored_it != values_stored_.end())
    {
        StoredValueRecord stored_value = stored_it->second;
        values_stored_[result_id] = std::move(stored_value);
        changed_trace_state = true;
    }
    else if (values_stored_.erase(result_id) != 0)
    {
        changed_trace_state = true;
    }

    if (changed_trace_state)
    {
        InvalidateDataSourceTraceCache();
    }
}

void SPIRVSimulator::Op_CopyLogical(const Instruction& instruction)
{
    /*
    OpCopyLogical

    Make a logical copy of Operand. Result Type must logically match Operand type.
    */
    assert(instruction.opcode == spv::Op::OpCopyLogical);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t object_id = instruction.words[3];

    const Type& type        = GetTypeByTypeId(type_id);
    const Type& object_type = GetTypeByResultId(object_id);

    assertmc(type.kind == object_type.kind,
            "OpCopyLogical result type does not match object type");

    SetValue(result_id, CopyValue(GetValue(object_id)));
    TransferFlags(result_id, object_id);
    CopyNonFlagValueMetadata(result_id, object_id);
    CopyInvocationDependenceMetadata(result_id, object_id);
    CopyWholeObjectStridedElementSpan(result_id, object_id);
    CopyWholeObjectElementwiseRelation(result_id, object_id);

    bool changed_trace_state = false;
    auto stored_it = values_stored_.find(object_id);
    if (stored_it != values_stored_.end())
    {
        StoredValueRecord stored_value = stored_it->second;
        values_stored_[result_id] = std::move(stored_value);
        changed_trace_state = true;
    }
    else if (values_stored_.erase(result_id) != 0)
    {
        changed_trace_state = true;
    }

    if (changed_trace_state)
    {
        InvalidateDataSourceTraceCache();
    }
}

void SPIRVSimulator::Op_Store(const Instruction& instruction)
{
    /*
    OpStore

    Store through a pointer.

    Pointer is the pointer to store through. Its type must be an OpTypePointer whose Type operand is the same as the
    type of Object. Object is the object to store.

    If present, any Memory Operands must begin with a memory operand literal.
    If not present, it is the same as specifying the memory operand None.
    */
    assert(instruction.opcode == spv::Op::OpStore);

    uint32_t        pointer_id = instruction.words[1];
    uint32_t        result_id  = instruction.words[2];
    const PointerV& pointer    = std::get<PointerV>(GetValue(pointer_id));

    if (PointeeValueIsDescriptorBuffer(pointer))
    {
        // A value is being written to a descriptor buffer, this means we need to mark the output value source as
        // a potential descriptor candidate

        // If we have already been here, and we are returning from a continue block then skip further calls
        // if not, we process a potential descriptor writeout
        size_t pc = call_stack_.back().pc;
        if ((current_block_id_ != prev_block_id_) || !merged_descriptor_write_count.contains(pc))
        {
            if (merged_descriptor_write_count.contains(pc))
            {
                merged_descriptor_write_count[pc] += 1;
            }
            else
            {
                merged_descriptor_write_count[pc] = 0;
            }
            // First, find all potential data sources
            uint32_t should_skip_flags = 0;
            std::vector<DataSourceBits> data_sources = FindDataSourcesFromResultID(result_id, &should_skip_flags);

            // Then, determine if its unlikely to be candidates.
            // The current heuristics are:
            // - If any data source is a float, skip it and assume its not a candidate
            // - If any data source was operated on using any arithmetic operation, skip it and assume its not a candidate
            // If none of these conditions are met, we mark all sources as candidates
            if (!should_skip_flags)
            {
                // This is a valid candidate, next we want to check if we are in a loop, and if so we (may) merge consequtive writes into one descriptor value
                uint32_t descriptor_size_id = 0;
                bool is_static_writeout = true;
                if (cfg_.blocks[current_block_id_].loop_merge != 0)
                {
                    // For now, only normal loops, if we encounter a do-while here just crash for now and clearly report it so we can add support for it later
                    uint32_t loop_merge_id = cfg_.blocks[current_block_id_].loop_merge;
                    uint32_t loop_terminator_id = loop_merge_id + 1;

                    const Instruction& terminator_instruction = instructions_[GetInstructionIndexForResultId(loop_terminator_id)];

                    // If loop merge is immidiately followed by a OpBranchConditional we take the conditional and use it to derive the size
                    if (terminator_instruction.opcode == spv::Op::OpBranchConditional)
                    {
                        is_static_writeout = false;
                        uint32_t condition_id = terminator_instruction.words[1];
                        const Instruction& condition_instruction = instructions_[GetInstructionIndexForResultId(condition_id)];

                        descriptor_size_id = DeriveDescriptorSizeID(condition_instruction);

                        if (descriptor_size_id == 0)
                        {
                            // Assume this is not a descriptor writeout and stop further processing
                            // TODO: Here we could save some state to not do the work again in the future if
                            //       the code loops back to the same instruction sequence
                        }
                        else
                        {
                            size_t chunk_bitsize = GetBitsizeOfTargetType(pointer);
                            size_t bitsize_of_size_type = GetBitsizeOfType(GetTypeID(descriptor_size_id));

                            std::vector<DataSourceBits> dsize_variable_data_sources = FindDataSourcesFromResultID(descriptor_size_id);

                            // We now have (or can trivially get in one function call):
                            // - The size and type of the chunks in which the descriptor is written out
                            // - The input source of all the bits in the chunks that together became a potential descriptor
                            // - The value, size and type of the descriptor size variable
                            // - The input source of all bits that eventually became the descriptor size variable
                            // These should all be written out to the descriptor candidate list in a good, clean way.
                            // For now we hold off on this, as we will need to properly test this on a real use case before
                            // going further (because all this data can be hard for the user to interpret and process,
                            // we should ideally automate as much of it as we can with helpers internal to the simulator).
                            std::cout << "Descriptor size and output candidate found! RID for size was: " <<  descriptor_size_id << " RID for descriptor was: " << result_id << std::endl;
                            std::cout << "Congratulations on finding a case where full descriptor tracking is needed, contact the SPIRV-simulator devs to add support for this asap!" << std::endl;
                        }
                    }
                    // If the loop merge is followed by a OpBranch we assume its a do-while and crash for now
                    else if (terminator_instruction.opcode == spv::Op::OpBranch)
                    {
                        std::cout << "DoWhile loops not handled by descriptor code. Add support for this." << std::endl;
                        assertxc("DoWhile loops not handled by descriptor code. Add support for this.");
                    }
                }

                // Here we assume this is not a descriptor, but raise a warning just in case (could be a non-portable app)
                if (is_static_writeout)
                {
                    std::cout << "WARNING: Write of non-dynamic size value to descriptor buffer. This may be fine, but could also indicate non portable code if this actually is a fixed size descriptor." << std::endl;
                }
            }
        }
    }

    const bool can_write_pointer = !(is_execution_fork && (pointer.pointee_flags & SPS_FLAG_HAS_NEGATIVE_INDEX)) &&
                                   pointer.pointer_handle != 0;

    bool is_legacy_storage_buffer = false;
    if (pointer.storage_class == spv::StorageClass::StorageClassUniform)
    {
        const Type& base_pointer_type = GetTypeByTypeId(pointer.base_type_id);
        if (base_pointer_type.kind == Type::Kind::Pointer)
        {
            const uint32_t root_type_id = base_pointer_type.pointer.pointee_type_id;
            const Type&    root_type    = GetTypeByTypeId(root_type_id);
            is_legacy_storage_buffer = root_type.kind == Type::Kind::Struct &&
                                       HasDecorator(root_type_id, spv::Decoration::DecorationBufferBlock);
        }
    }

    const bool is_external_linear_store = pointer.storage_class == spv::StorageClass::StorageClassStorageBuffer ||
                                          pointer.storage_class == spv::StorageClass::StorageClassPhysicalStorageBuffer ||
                                          is_legacy_storage_buffer;
    bool compressed_writeback_done = false;
    if (is_external_linear_store && can_write_pointer)
    {
        if (!active_elementwise_sources_.empty() ||
            (memory_flag_tracker_ && memory_flag_tracker_->hasActiveUniformDerivedClasses()))
        {
            // Build the destination geometry once for both pre-write registries.
            const ExternalWriteFootprint footprint = BuildExternalWriteFootprint(pointer_id, pointer);

            // Preserve or invalidate load-time sources before byte mutation.
            PrepareElementwiseSourcesBeforeExternalWrite(footprint);

            // Retire persistent classifications invalidated by this write.
            InvalidateUniformDerivedClasses(footprint);
        }

        CompressedOperationResult compressed_result = TryCompressedElementwiseExternalStore(pointer_id, result_id);
        if (compressed_result == CompressedOperationResult::NotApplicable)
        {
            compressed_result = TryCompressedFixedValueExternalStore(pointer_id, result_id);
        }

        switch (compressed_result)
        {
            case CompressedOperationResult::Complete:
                compressed_writeback_done = true;
                break;
            case CompressedOperationResult::NotApplicable:
                // Neither compressed mode applies. If metadata still proves
                // that the object or destination covers multiple invocations,
                // the representative write cannot provide complete coverage.
                if (CanWriteValueTypeCarryHandlePayload(GetTypeByTypeId(GetTypeID(result_id))) &&
                    (HasKnownMultiInvocationCoverage(value_meta_[result_id]) ||
                     HasKnownMultiInvocationCoverage(value_meta_[pointer_id])))
                {
                    simulation_results_->full_dispatch_needed = true;
                }
                break;
            case CompressedOperationResult::Incomplete:
                // An applicable compressed mode could not reconstruct this store safely.
                // Map the shared Incomplete outcome to this write-side caller's
                // full-dispatch fallback. Pointer promotion maps the same outcome
                // to read_side_pointer_coverage_incomplete instead.
                simulation_results_->full_dispatch_needed = true;
                break;
        }
    }

    if (!compressed_writeback_done && !WritePointer(pointer, GetValue(result_id)))
    {
        return;
    }
    OverrideFlagsPointee(pointer_id, result_id);

    // Handle memory flag tracking
    uint32_t property_flags = 0;
    std::vector<DataSourceBits> data_sources = FindDataSourcesFromResultID(result_id, &property_flags);
    // Retaining every executed OpStore trace can dominate runtime/memory for
    // long-running shaders. The result is not used for correctness, so only
    // keep it when verbose diagnostics are enabled.
    if (verbose_)
    {
        size_t opstore_pc = call_stack_.back().pc;
        opstore_source_trace_cache_[opstore_pc].push_back({memory_trace_epoch_, property_flags, false, data_sources});
    }

    // Currently we only assume the change of a pointer or descriptor if
    // - It only has one input source and is not read from multiple different places
    // - None of its sources were floating point values
    // - None of its sources were involved in any kind of arithmetic operation
    // The first and last assumptions may need to be relaxed in the future if we encounter cases where descriptors
    // or pbuffer pointer are derived from such sources (which is possible, 3 is a potential case for descriptors, and 1
    // could happen to pointers through bitshifts)
    bool should_track_memory_metadata = !(property_flags & SPS_FLAG_IS_FLOAT_SOURCE);
    should_track_memory_metadata &= !(property_flags & SPS_FLAG_IS_ARITHMETIC_SOURCE);
    should_track_memory_metadata &= data_sources.size() == 1;
    should_track_memory_metadata &= pointer.storage_class != spv::StorageClass::StorageClassFunction;
    should_track_memory_metadata &= pointer.storage_class != spv::StorageClass::StorageClassImage;
    if (should_track_memory_metadata &&
        !(compressed_writeback_done && value_meta_[result_id].elementwise_relation.source))
    {
        std::pair<std::byte*, uint64_t> resolved_pointer = ResolvePointerV(pointer);
        auto data_source = data_sources[0];

        uint64_t src_pointer = bit_cast<uint64_t>(data_source.source_ptr) + data_source.byte_offset + data_source.bit_offset / 8;
        uint64_t dst_pointer = bit_cast<uint64_t>(resolved_pointer.first) + resolved_pointer.second;

        if (src_pointer && dst_pointer)
        {
            size_t dsize = data_source.bitcount / 8;
            StridedElementSpan destination;
            const bool has_destination = TryGetExternalWriteSpan(pointer_id, destination);
            assertmc(!compressed_writeback_done || has_destination,
                     "Completed compressed store has no valid destination span");
            const uint64_t count = compressed_writeback_done ? destination.count : 1;
            for (uint64_t i = 0; i < count; ++i)
            {
                if (compressed_writeback_done)
                {
                    (void)TryGetSpanElementAddress(destination, i, dst_pointer);
                }
                memory_flag_tracker_->copy(src_pointer, dst_pointer, dsize);
                memory_flag_tracker_->markLineage(dst_pointer, dsize, value_meta_[result_id].flags);
            }
        }
        else
        {
            value_meta_[result_id].flags |= SPS_FLAG_VALUE_IS_UNTRACKED;
            OverrideFlagsPointee(pointer_id, result_id);

            if (verbose_)
            {
                std::cout << "Memory tracking attempted for null pointer destination value. This means uninitialized input buffer data was part of the computation chain used to generate a OpStore output value." << std::endl;
            }
        }
    }
    else if (verbose_ && !((pointer.storage_class == spv::StorageClass::StorageClassFunction) || (pointer.storage_class == spv::StorageClass::StorageClassImage)))
    {
        std::cout << "Memory tracking skipped for result with id: " << result_id << " writeout to pointer with handle: " << pointer.pointer_handle << " due to incompatible data chain." << std::endl;
    }

    if (compressed_writeback_done &&
        memory_flag_tracker_ &&
        CanWriteValueTypeCarryHandlePayload(GetTypeByTypeId(GetTypeID(result_id))))
    {
        StridedElementSpan destination;
        assertmc(TryGetExternalWriteSpan(pointer_id, destination),
                 "Completed compressed store has no valid destination span");

        if (!memory_flag_tracker_->markUniformDerivedClass(
                destination.first_address,
                destination.byte_stride,
                destination.count,
                destination.element_size,
                value_meta_[result_id].flags | SPS_FLAG_UNIFORM_DERIVED_RANGE))
        {
            simulation_results_->full_dispatch_needed = true;
        }
    }

    if (ValueHoldsPbufferPtr(result_id))
    {
        // A candidate value has been written out, inform the user by adding to output candidate list
        const void* ptr_handle = bit_cast<const void*>(pointer.pointer_handle);
        PhysicalAddressCandidate output_candidate = {
            pointer.pointer_handle,
            GetPointerOffset(pointer),
            nullptr,
            ValueHoldsPbufferPtr(result_id)
        };

        simulation_results_->output_candidates[ptr_handle].push_back(output_candidate);
    }

    if (ValueIsArbitrary(result_id))
    {
        simulation_results_->had_arbitrary_write = true;
    }

    StoredValueMetadataSnapshot stored_meta = MakeStoredValueMetadataSnapshot(result_id);

    // Prevent later loads from restoring stale metadata from an overlapping
    // whole-object or subobject store.
    // TODO: This conservatively drops an ancestor snapshot after a subobject
    // store, including metadata for untouched siblings that only exists in that
    // snapshot. Preserve it once partial-store metadata merging and composite
    // provenance are supported.
    InvalidateOverlappingStoredValues(pointer);

    values_stored_[pointer_id] = StoredValueRecord{ result_id, pointer, stored_meta };

    // Also remember the store by resolved memory location. Relying only on
    // pointer_id misses store/load chains where equivalent pointers are built
    // with separate OpAccessChain instructions or across function boundaries.
    // This is intentionally done after the metadata work above so the map
    // reflects the final executed store.
    if (std::holds_alternative<PointerV>(GetValue(pointer_id)))
    {
        const PointerV& stored_pointer = std::get<PointerV>(GetValue(pointer_id));
        std::pair<std::byte*, uint64_t> resolved_pointer = ResolvePointerV(stored_pointer);
        values_stored_by_memory_location_[MakePointerLocationKey(stored_pointer, resolved_pointer.second)] =
            StoredValueRecord{ result_id, stored_pointer, stored_meta };
    }

    InvalidateDataSourceTraceCache();
}

void SPIRVSimulator::Op_AccessChain(const Instruction& instruction)
{
    /*
    OpAccessChain

    Create a pointer into a composite object.

    Result Type must be an OpTypePointer. Its Type operand must be the type reached by walking the Base’s type
    hierarchy down to the last provided index in Indexes, and its Storage Class operand must be the same as the
    Storage Class of Base.
    If Result Type is an array-element pointer that is decorated with ArrayStride, its Array Stride must match the
    Array Stride of the array’s type. If the array’s type is not decorated with ArrayStride, Result Type also must not
    be decorated with ArrayStride.

    Base must be a pointer, pointing to the base of a composite object.

    Indexes walk the type hierarchy to the desired depth, potentially down to scalar granularity.
    The first index in Indexes selects the top-level member/element/component/column of the base composite.
    All composite constituents use zero-based numbering, as described by their OpType…​ instruction.
    The second index applies similarly to that result, and so on. Once any non-composite type is reached, there must be
    no remaining (unused) indexes.

    Each index in Indexes
    - must have a scalar integer type
    - is treated as signed
    - if indexing into a structure, must be an OpConstant whose value is in bounds for selecting a member
    - if indexing into a vector, array, or matrix, with the result type being a logical pointer type,
      causes undefined behavior if not in bounds.
    */
    assert(instruction.opcode == spv::Op::OpAccessChain || instruction.opcode == spv::Op::OpInBoundsAccessChain);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t base_id   = instruction.words[3];

    const Value& base_value = GetValue(base_id);
    const Type&  base_type  = GetTypeByResultId(base_id);

    assertmc(std::holds_alternative<PointerV>(base_value),
            "Attempt to use OpAccessChain on a non-pointer value");

    PointerV new_pointer = std::get<PointerV>(base_value);
    new_pointer.idx_path.reserve(new_pointer.idx_path.size() + instruction.word_count - 4);
    const bool is_logical_pointer =
        base_type.pointer.storage_class != spv::StorageClass::StorageClassPhysicalStorageBuffer;

    if (values_stored_.find(base_id) != values_stored_.end())
    {
        StoredValueRecord stored_value = values_stored_[base_id];
        values_stored_[result_id] = std::move(stored_value);
        InvalidateDataSourceTraceCache();
    }

    for (auto i = 4; i < instruction.word_count; ++i)
    {
        const Value& index_value = GetValue(instruction.words[i]);

        if (std::holds_alternative<uint64_t>(index_value))
        {
            const uint64_t index = std::get<uint64_t>(index_value);
            // Vulkan integer types are at least 8 bits wide, so common small
            // indices cannot be negative at any supported width.
            if (is_logical_pointer && index >= 0x80)
            {
                const uint64_t sign_bit = uint64_t{ 1 } << (GetIntegerWidthByResultId(instruction.words[i]) - 1);
                if ((index & sign_bit) != 0)
                {
                    new_pointer.pointee_flags |= SPS_FLAG_HAS_NEGATIVE_INDEX;
                }
            }
            new_pointer.idx_path.push_back(static_cast<uint32_t>(index));
        }
        else if (std::holds_alternative<int64_t>(index_value))
        {
            const int64_t signed_index = std::get<int64_t>(index_value);
            if (is_logical_pointer && signed_index < 0)
            {
                new_pointer.pointee_flags |= SPS_FLAG_HAS_NEGATIVE_INDEX;
            }
            new_pointer.idx_path.push_back(static_cast<uint32_t>(signed_index));
        }
        else
        {
            assertxc("Index not of integer type in Op_AccessChain");
        }
    }

    if (base_type.pointer.storage_class == spv::StorageClass::StorageClassPhysicalStorageBuffer)
    {
        physical_address_pointers_.push_back(new_pointer);
    }

    const Type& result_type         = GetTypeByTypeId(type_id);
    const Type& result_pointee_type = GetTypeByTypeId(result_type.pointer.pointee_type_id);
    const bool  is_nested_pbuffer_pointer =
        (result_pointee_type.kind == Type::Kind::Pointer) &&
        (result_pointee_type.pointer.storage_class == spv::StorageClass::StorageClassPhysicalStorageBuffer);
    if (is_nested_pbuffer_pointer)
    {
        new_pointer.pointee_flags |= SPS_FLAG_IS_PBUFFER_PTR;
    }

    // TODO: Compare pointer with candidates here and track

    SetValue(result_id, new_pointer);
    TransferFlags(result_id, base_id);

    DenseAccessChainIndexSelection dynamic_index_selection;
    const bool has_dense_address_range = TrySetDenseAccessChainAddressRange(instruction, new_pointer, &dynamic_index_selection);
    // TrySetDenseAccessChainAddressRange marks the result metadata when it finds a thread-dependent index,
    // even if dense-range construction later fails.
    const bool is_thread_specific_access = ValueIsThreadSpecific(result_id);

    if (is_nested_pbuffer_pointer)
    {
        // This pointer points to a physical storage buffer pointer.
        // This is the semi-easy case where we can extract the location of the physical
        // pointer from this pointer's offsets and storage class, but with the caveat that the resulting pointer
        // is itself stored in a physical storage buffer (hence we need the containing buffer to find its actual
        // address)

        // Prefer complete dense slot coverage; queue the representative pair only when expansion is unavailable.
        const bool queued_dense = has_dense_address_range &&
                                  TryQueueDenseReadSidePbufferPointers(result_id, new_pointer, dynamic_index_selection);
        if (!queued_dense)
        {
            if (is_thread_specific_access)
            {
                // Dense expansion did not prove complete coverage of all thread-specific slots.
                // This flag only reports incomplete read-side pointer coverage; it does not
                // recover missing use-sites or automatically set full_dispatch_needed.
                // When gfxr adds fallback support, it must explicitly consume this state
                // and decide whether to run full dispatch, enumerate the range in segments,
                // or use another heavier read-side coverage path.
                simulation_results_->read_side_pointer_coverage_incomplete = true;
            }

            const std::optional<Value> ppointer_value = ReadPointer(new_pointer);
            if (!ppointer_value || !std::holds_alternative<PointerV>(*ppointer_value))
            {
                return;
            }

            pointers_to_physical_address_pointers_.emplace_back(
                new_pointer, std::get<PointerV>(*ppointer_value));
        }
    }
}

void SPIRVSimulator::Op_Function(const Instruction& instruction)
{
    /*
    OpFunction

    Add a function. This instruction must be immediately followed by one OpFunctionParameter instruction per each
    formal parameter of this function. This function’s body or declaration terminates with the next OpFunctionEnd
    instruction.

    Result Type must be the same as the Return Type declared in Function Type.

    Function Type is the result of an OpTypeFunction, which declares the types of the return value and parameters of the
    function.
    */
    assert(instruction.opcode == spv::Op::OpFunction);
    // Nothing to do, we handle this when parsing instructions
}

void SPIRVSimulator::Op_FunctionEnd(const Instruction& instruction)
{
    /*
    OpFunctionEnd

    Last instruction of a function.
    */
    // This is a NOP in our design
    assert(instruction.opcode == spv::Op::OpFunctionEnd);
}

void SPIRVSimulator::Op_FunctionCall(const Instruction& instruction)
{
    /*
    OpFunctionCall

    Call a function.

    Result Type is the type of the return value of the function.
    It must be the same as the Return Type operand of the Function Type operand of the Function operand.

    Function is an OpFunction instruction. This could be a forward reference.

    Argument N is the object to copy to parameter N of Function.

    Note: A forward call is possible because there is no missing type information: Result Type must match the Return
    Type of the function, and the calling argument types must match the formal parameter types.
    */
    assert(instruction.opcode == spv::Op::OpFunctionCall);

    uint32_t result_id   = instruction.words[2];
    uint32_t function_id = instruction.words[3];

    FunctionInfo& function_info = funcs_[function_id];
    if (!speculation_context_)
    {
        speculation_context_ = std::make_shared<SpeculationContext>();
    }

    const bool inherits_collapsed_control_flow = IsUnderCollapsedControlFlow();

    Frame callee_frame{
        function_info.first_inst_index,
        result_id,
        current_heap_index_,
        current_block_id_,
        speculation_context_->next_function_invocation_id++,
        inherits_collapsed_control_flow,
        std::move(loop_stack_)
    };
    loop_stack_.clear();
    call_stack_.push_back(std::move(callee_frame));

    bool changed_trace_state = false;
    uint32_t parameter_index = 0;
    for (auto i = 4; i < instruction.word_count; ++i)
    {
        // Push parameters to the local scope
        uint32_t param_id = function_info.parameter_ids_[parameter_index];
        uint32_t arg_id   = instruction.words[i];

        values_[param_id] = GetValue(arg_id);
        value_meta_[param_id] = value_meta_[arg_id];
        if (values_stored_.find(arg_id) != values_stored_.end())
        {
            StoredValueRecord stored_value = values_stored_[arg_id];
            values_stored_[param_id] = std::move(stored_value);
            changed_trace_state = true;
        }
        else if (values_stored_.erase(param_id) != 0)
        {
            // Parameter IDs are reused each time the callee executes. If the
            // previous call had a reaching store for this parameter but the
            // current argument does not, the old mapping must not leak.
            changed_trace_state = true;
        }

        parameter_index += 1;
    }

    if (changed_trace_state)
    {
        InvalidateDataSourceTraceCache();
    }
}

void SPIRVSimulator::Op_Label(const Instruction& instruction)
{
    /*
    OpLabel

    The label instruction of a block.

    References to a block are through the Result <id> of its label.
    */
    assert(instruction.opcode == spv::Op::OpLabel);

    // We are entering a block, track metadata
    uint32_t result_id = instruction.words[1];
    prev_block_id_     = current_block_id_;
    current_block_id_  = result_id;

    // If we entered a new block, handle any loop related transitions
    if (current_block_id_ != prev_block_id_)
    {
        OnEnterBlockHandleLoops();
        current_merge_block_id_    = 0;
        current_continue_block_id_ = 0;
    }

    if (is_execution_fork && fork_exit_block_id_ != 0 &&
        current_block_id_ == fork_exit_block_id_)
    {
        // We are done, merge back and communicate fork info to the callee
        call_stack_.clear();
    }
}

void SPIRVSimulator::Op_Branch(const Instruction& instruction)
{
    /*
    OpBranch

    Unconditional branch to Target Label.
    Target Label must be the Result <id> of an OpLabel instruction in the current function.
    This instruction must be the last instruction in a block.
    */
    assert(instruction.opcode == spv::Op::OpBranch);

    uint32_t result_id    = instruction.words[1];
    call_stack_.back().pc = GetInstructionIndexForResultId(result_id);
}

void SPIRVSimulator::Op_BranchConditional(const Instruction& instruction)
{
    /*
    OpBranchConditional

    If Condition is true, branch to True Label, otherwise branch to False Label.

    Condition must be a Boolean type scalar.

    True Label must be an OpLabel in the current function.
    False Label must be an OpLabel in the current function.
    Starting with version 1.6, True Label and False Label must not be the same <id>.
    Branch weights are unsigned 32-bit integer literals.
    There must be either no Branch Weights or exactly two branch weights.
    If present, the first is the weight for branching to True Label, and the second is the
    weight for branching to False Label. The implied probability that a branch is taken is
    its weight divided by the sum of the two Branch weights. At least one weight must be non-zero.
    A weight of zero does not imply a branch is dead or permit its removal; branch weights are only hints.
    The sum of the two weights must not overflow a 32-bit unsigned integer.

    This instruction must be the last instruction in a block.
    */
    assert(instruction.opcode == spv::Op::OpBranchConditional);
    assert(!call_stack_.empty() && call_stack_.back().pc != 0);

    const size_t control_instruction_index = call_stack_.back().pc - 1;
    uint32_t     condition_id              = instruction.words[1];
    uint32_t     label_1_id                = instruction.words[2];
    uint32_t     label_2_id                = instruction.words[3];

    uint32_t forced_target = 0;
    if (ConsumeForcedControlTarget(control_instruction_index, forced_target))
    {
        // Keep the concrete representative consistent with the forced edge,
        // but retain the arbitrary flag so later uses of the condition remain
        // conservatively unknown.
        SetValue(condition_id,
                 static_cast<uint64_t>(forced_target == label_1_id),
                 false);
        call_stack_.back().pc = GetInstructionIndexForResultId(forced_target);
        return;
    }

    uint64_t condition    = std::get<uint64_t>(GetValue(condition_id));
    uint32_t target_label = condition ? label_1_id : label_2_id;

    // Once an arbitrary-controlled loop is collapsed, explore all structured
    // control-flow edges in its body, not only branches whose current scalar
    // happens to carry the arbitrary flag. This reaches pointer operations
    // guarded by loop-index-dependent conditions without executing thousands
    // of concrete iterations.
    const bool condition_is_arbitrary     = ValueIsArbitrary(condition_id);
    const bool under_collapsed_control    = IsUnderCollapsedControlFlow();
    const bool collapsed_control_only     = under_collapsed_control && !condition_is_arbitrary;
    if (condition_is_arbitrary || under_collapsed_control)
    {
        if (!speculation_context_)
        {
            speculation_context_ = std::make_shared<SpeculationContext>();
        }

        std::vector<uint32_t> targets{ label_1_id };
        if (label_2_id != label_1_id)
        {
            targets.push_back(label_2_id);
        }

        const auto loop_exit = GetInnermostLoopExitTarget(targets);
        if (loop_exit)
        {
            // Canonicalize this loop's dynamic iteration in all branch-edge
            // keys. Concrete enclosing loops remain in the key, so alternate
            // pointer accesses are still explored once per known outer index.
            speculation_context_->collapsed_loop_activations.insert(loop_exit->activation_id);
        }

        bool                  covered_new_edge = false;
        std::vector<uint32_t> fork_targets;
        for (uint32_t candidate_target : targets)
        {
            const bool inserted = speculation_context_->covered_edges
                                      .insert(MakeSpeculationEdgeKey(control_instruction_index,
                                                                     candidate_target))
                                      .second;
            covered_new_edge |= inserted;

            if (inserted && candidate_target != target_label)
            {
                fork_targets.push_back(candidate_target);
            }
        }
        // Mark every outgoing edge before starting a child execution. A nested
        // fork that reaches this same branch therefore cannot recursively
        // reproduce the same path tree.
        // A while-style loop can place OpLoopMerge in the loop header and its
        // actual conditional branch in a following condition block. In that
        // case the current block has no merge instruction of its own, but the
        // fork must still stop at the enclosing loop merge.
        const uint32_t merge_block_id =
            loop_exit ? loop_exit->target : GetStructuredMergeBlock(current_block_id_);
        for (uint32_t fork_target : fork_targets)
        {
            ExecuteSpeculativeFork(control_instruction_index, fork_target, merge_block_id);
        }

        // Once both outcomes of an arbitrary loop-exit test have been covered,
        // another trip around the loop cannot discover a new control-flow edge.
        // Prefer the exit rather than running until MAX_LOOP_COUNT. This is the
        // key bound for arbitrary nested loops.
        if (loop_exit)
        {
            const uint32_t loop_exit_target = loop_exit->target;
            const bool should_force_exit_now =
                target_label != loop_exit_target &&
                ((!covered_new_edge) || (collapsed_control_only && !fork_targets.empty()));
            if (should_force_exit_now)
            {
                target_label = loop_exit_target;
                speculation_context_->forced_loop_exit_count += 1;

                if (verbose_)
                {
                    std::cout << "Forced exit from collapsed loop at block: "
                              << current_block_id_ << std::endl;
                }
            }
        }
    }

    call_stack_.back().pc = GetInstructionIndexForResultId(target_label);
}

void SPIRVSimulator::Op_Return(const Instruction& instruction)
{
    /*
    OpReturn

    Return with no value from a function with void return type.
    This instruction must be the last instruction in a block.
    */
    assert(instruction.opcode == spv::Op::OpReturn);

#ifdef DEBUG_BUILD
    // Clear the heap for better error checking
    uint32_t stack_heap_index = call_stack_.back().func_heap_index;
    for (auto heap_index = stack_heap_index; heap_index < current_heap_index_; ++heap_index)
    {
        function_heap_[heap_index] = std::monostate{};
    }
    // TODO: Maybe clear locals as well
#endif

    while (!loop_stack_.empty())
    {
        const uint32_t loop_header = loop_stack_.back().header;
        on_loop_exit(loop_header);
        loop_stack_.pop_back();
    }

    current_heap_index_ = call_stack_.back().func_heap_index;
    current_block_id_   = call_stack_.back().caller_block_id;
    std::vector<ActiveLoop> caller_loop_stack =
        std::move(call_stack_.back().caller_loop_stack);

    call_stack_.pop_back();
    loop_stack_ = std::move(caller_loop_stack);
}

void SPIRVSimulator::Op_ReturnValue(const Instruction& instruction)
{
    /*
    OpReturnValue

    Return a value from a function.

    Value is the value returned, by copy, and must match the Return Type operand of the OpTypeFunction
    type of the OpFunction body this return instruction is in. Value must not have type OpTypeVoid.

    This instruction must be the last instruction in a block.
    */
    assert(instruction.opcode == spv::Op::OpReturnValue);

    uint32_t value_id     = instruction.words[1];
    uint32_t result_id    = call_stack_.back().result_id;
    Value    return_value = GetValue(value_id);

    auto it = values_stored_.find(value_id);
    if (it != values_stored_.end())
    {
        StoredValueRecord stored_value = it->second;
        values_stored_[result_id] = std::move(stored_value);
        InvalidateDataSourceTraceCache();
    }
    else if (values_stored_.erase(result_id) != 0)
    {
        InvalidateDataSourceTraceCache();
    }

    // Capture the concrete data-source trace for this executed call before
    // unwinding the callee frame. The result ID belongs to the OpFunctionCall
    // instruction in the caller, while value_id belongs to the callee. Tracing
    // it later can be ambiguous if this function is called multiple times.
    {
        uint32_t return_property_flags = 0;
        std::vector<DataSourceBits> return_sources = FindDataSourcesFromResultID(value_id, &return_property_flags);
        call_return_source_cache_[result_id] = { return_property_flags, return_sources };
        InvalidateDataSourceTraceCache();
    }

#ifdef DEBUG_BUILD
    // Clear the heap for better error checking
    uint32_t stack_heap_index = call_stack_.back().func_heap_index;
    for (auto heap_index = stack_heap_index; heap_index < current_heap_index_; ++heap_index)
    {
        function_heap_[heap_index] = std::monostate{};
    }
    // TODO: Maybe clear locals as well
#endif

    while (!loop_stack_.empty())
    {
        const uint32_t loop_header = loop_stack_.back().header;
        on_loop_exit(loop_header);
        loop_stack_.pop_back();
    }

    current_heap_index_ = call_stack_.back().func_heap_index;
    current_block_id_   = call_stack_.back().caller_block_id;
    std::vector<ActiveLoop> caller_loop_stack =
        std::move(call_stack_.back().caller_loop_stack);

    call_stack_.pop_back();
    loop_stack_ = std::move(caller_loop_stack);

    if (call_stack_.size())
    {
        SetValue(result_id, return_value);
        TransferFlags(result_id, value_id);
    }
}

void SPIRVSimulator::Op_FAdd(const Instruction& instruction)
{
    /*
    OpFAdd

    Floating-point addition of Operand 1 and Operand 2.
    Result Type must be a scalar, vector or cooperative matrix of floating-point type.
    The types of Operand 1 and Operand 2 both must be the same as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpFAdd);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];

    const Type& type = GetTypeByTypeId(type_id);

    if (type.kind == Type::Kind::CooperativeMatrixKHR)
    {
        uint32_t op1_id = instruction.words[3];
        uint32_t op2_id = instruction.words[4];

        const Type& op1_type = GetTypeByResultId(op1_id);
        const Type& op2_type = GetTypeByResultId(op2_id);
        const Type& result_type = GetTypeByResultId(result_id);

        assertmc(op1_type.kind == Type::Kind::CooperativeMatrixKHR,
                "Op1 must be Cooperative Matrix");
        assertmc(op2_type.kind == Type::Kind::CooperativeMatrixKHR,
                "Op2 must be Cooperative Matrix");
        assertmc(GetTypeByTypeId(op1_type.coopMatrix.component_type_id).kind ==
                GetTypeByTypeId(op2_type.coopMatrix.component_type_id).kind &&
                GetTypeByTypeId(op1_type.coopMatrix.component_type_id).kind == Type::Kind::Float,
                "matrix component type must be same for both operands and Float");

        const Value& op1_val = GetValue(op1_id);
        const Value& op2_val = GetValue(op2_id);

        assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(op1_val),
                "what? op1 is coopMatrix, but does not contain MatrixV");
        assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(op2_val),
                "what? op2 is coopMatrix, but does not contain MatrixV");
        std::shared_ptr<MatrixV> op1_matrix = std::get<std::shared_ptr<MatrixV>>(op1_val);
        std::shared_ptr<MatrixV> op2_matrix = std::get<std::shared_ptr<MatrixV>>(op2_val);

        auto bin_op_div = [](const Value& lhs, const Value& rhs) -> Value {
            return std::get<double>(lhs) + std::get<double>(rhs);
        };

        std::shared_ptr<MatrixV> result = MatrixElementWiseOp(op1_matrix, op2_matrix, bin_op_div);
        assertmc(result != nullptr, "OpFAdd failed on cooperative Matrix");

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        const Value& val_op1 = GetValue(instruction.words[3]);
        const Value& val_op2 = GetValue(instruction.words[4]);

        assertmc((std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                 std::holds_alternative<std::shared_ptr<VectorV>>(val_op2)),
                "Operands not of vector type in Op_FAdd");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands not of equal/correct length in Op_FAdd");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc((std::holds_alternative<double>(vec1->elems[i]) && std::holds_alternative<double>(vec2->elems[i])),
                    "vector contains non-doubles in Op_FAdd");
            double elem_result = std::get<double>(vec1->elems[i]) + std::get<double>(vec2->elems[i]);
            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Float)
    {
        Value        result;
        const Value& op1 = GetValue(instruction.words[3]);
        const Value& op2 = GetValue(instruction.words[4]);

        assertmc((std::holds_alternative<double>(op1) && std::holds_alternative<double>(op2)),
                "Operands not of float type in Op_FAdd");

        result = std::get<double>(op1) + std::get<double>(op2);

        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type for Op_FAdd, must be vector or float");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_ExtInst(const Instruction& instruction)
{
    /*
    Execute an instruction in an imported set of extended instructions.

    Result Type is defined, per Instruction, in the external specification for Set.
    Set is the result of an OpExtInstImport instruction.
    Instruction is the enumerant of the instruction to execute within Set.
    It is an unsigned 32-bit integer. The semantics of the instruction are defined in the external specification for
    Set.

    Operand 1, …​ are the operands to the extended instruction.
    */
    assert(instruction.opcode == spv::Op::OpExtInst);

    uint32_t type_id             = instruction.words[1];
    uint32_t result_id           = instruction.words[2];
    uint32_t set_id              = instruction.words[3];
    uint32_t instruction_literal = instruction.words[4];

    assertmc(extended_imports_.find(set_id) != extended_imports_.end(),
            "Unsupported set ID (it has not been imported9) for Op_ExtInst");

    std::string                     set_literal   = extended_imports_[set_id];
    const std::span<const uint32_t> operand_words = std::span<const uint32_t>(instruction.words).subspan(5);
    if (!std::strncmp(set_literal.c_str(), "GLSL.std.450", set_literal.length()))
    {
        GLSLExtHandler(type_id, result_id, instruction_literal, operand_words);
    }
    else if (set_literal.starts_with("NonSemantic."))
    {
        // Non-semantic instructions do not affect shader execution and their
        // result IDs may only be consumed by other non-semantic instructions.
        // In particular, DebugPrintf has a void result type, for which there is
        // no value to synthesize.
        return;
    }
    else
    {
        if (verbose_)
        {
            std::cout << execIndent << "OpExtInst set with literal: " << set_literal
                      << " (length: " << set_literal.length() << ") " << " does not exist" << std::endl;
        }
        SetValue(result_id, MakeDefault(type_id));
        SetFlags(result_id, SPS_FLAG_UNINITIALIZED | SPS_FLAG_IS_ARBITRARY);
    }
}

void SPIRVSimulator::Op_SelectionMerge(const Instruction& instruction)
{
    /*
    OpSelectionMerge

    Declare a structured selection.

    This instruction must immediately precede either an OpBranchConditional or OpSwitch instruction.
    That is, it must be the second-to-last instruction in its block.

    Merge Block is the label of the merge block for this structured selection.

    See Structured Control Flow for more detail.
    */
    assert(instruction.opcode == spv::Op::OpSelectionMerge);

    uint32_t merge_block_id = instruction.words[1];

    current_merge_block_id_    = merge_block_id;
    current_continue_block_id_ = 0;
}

void SPIRVSimulator::Op_LoopMerge(const Instruction& instruction)
{
    /*
    OpLoopMerge

    Declare a structured loop.

    This instruction must immediately precede either an OpBranch or OpBranchConditional instruction.
    That is, it must be the second-to-last instruction in its block.

    Merge Block is the label of the merge block for this structured loop.

    Continue Target is the label of a block targeted for processing a loop "continue".

    Loop Control Parameters appear in Loop Control-table order for any Loop Control setting that requires such a
    parameter.

    See Structured Control Flow for more detail.
    */
    assert(instruction.opcode == spv::Op::OpLoopMerge);

    uint32_t merge_block_id     = instruction.words[1];
    uint32_t continue_target_id = instruction.words[2];

    current_merge_block_id_    = merge_block_id;
    current_continue_block_id_ = continue_target_id;
}

void SPIRVSimulator::Op_FMul(const Instruction& instruction)
{
    /*
    OpFMul

    Floating-point multiplication of Operand 1 and Operand 2.
    Result Type must be a scalar or vector of floating-point type.
    The types of Operand 1 and Operand 2 both must be the same as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpFMul);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];

    const Type& type = GetTypeByTypeId(type_id);

    if (type.kind == Type::Kind::CooperativeMatrixKHR)
    {
        uint32_t op1_id = instruction.words[3];
        uint32_t op2_id = instruction.words[4];

        const Type& op1_type = GetTypeByResultId(op1_id);
        const Type& op2_type = GetTypeByResultId(op2_id);
        const Type& result_type = GetTypeByResultId(result_id);

        assertmc(op1_type.kind == Type::Kind::CooperativeMatrixKHR,
                "Op1 must be Cooperative Matrix");
        assertmc(op2_type.kind == Type::Kind::CooperativeMatrixKHR,
                "Op2 must be Cooperative Matrix");
        assertmc(GetTypeByTypeId(op1_type.coopMatrix.component_type_id).kind ==
                GetTypeByTypeId(op2_type.coopMatrix.component_type_id).kind &&
                GetTypeByTypeId(op1_type.coopMatrix.component_type_id).kind == Type::Kind::Float,
                "matrix component type must be same for both operands and Float");

        const Value& op1_val = GetValue(op1_id);
        const Value& op2_val = GetValue(op2_id);

        assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(op1_val),
                "what? op1 is coopMatrix, but does not contain MatrixV");
        assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(op2_val),
                "what? op2 is coopMatrix, but does not contain MatrixV");
        std::shared_ptr<MatrixV> op1_matrix = std::get<std::shared_ptr<MatrixV>>(op1_val);
        std::shared_ptr<MatrixV> op2_matrix = std::get<std::shared_ptr<MatrixV>>(op2_val);

        auto bin_op_div = [](const Value& lhs, const Value& rhs) -> Value {
            return std::get<double>(lhs) * std::get<double>(rhs);
        };

        std::shared_ptr<MatrixV> result = MatrixElementWiseOp(op1_matrix, op2_matrix, bin_op_div);
        assertmc(result != nullptr, "OpFMul failed on cooperative Matrix");

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        const Value& val_op1 = GetValue(instruction.words[3]);
        const Value& val_op2 = GetValue(instruction.words[4]);

        assertmc((std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                 std::holds_alternative<std::shared_ptr<VectorV>>(val_op2)),
                "Operands not of vector type in Op_FMul");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands not of equal/correct length in Op_FMul");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc((std::holds_alternative<double>(vec1->elems[i]) && std::holds_alternative<double>(vec2->elems[i])),
                    "vector contains non-doubles in Op_FMul");
            double elem_result = std::get<double>(vec1->elems[i]) * std::get<double>(vec2->elems[i]);
            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Float)
    {
        Value        result;
        const Value& op1 = GetValue(instruction.words[3]);
        const Value& op2 = GetValue(instruction.words[4]);

        assertmc((std::holds_alternative<double>(op1) && std::holds_alternative<double>(op2)),
                "Operands are not floats/doubles in Op_FMul");

        result = std::get<double>(op1) * std::get<double>(op2);

        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type for Op_FMul, must be vector or float");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_INotEqual(const Instruction& instruction)
{
    /*
    OpINotEqual

    Integer comparison for inequality.
    Result Type must be a scalar or vector of Boolean type.

    The type of Operand 1 and Operand 2 must be a scalar or vector of integer type.
    They must have the same component width, and they must have the same number of components as Result Type.
    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpINotEqual);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];

    const Type& type = GetTypeByTypeId(type_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        const Value& val_op1 = GetValue(instruction.words[3]);
        const Value& val_op2 = GetValue(instruction.words[4]);

        assertmc((std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                 std::holds_alternative<std::shared_ptr<VectorV>>(val_op2)),
                "Operands not of vector type in Op_INotEqual");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands not of equal/correct length in Op_INotEqual");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            uint64_t elem_result;

            // This should compare equal if different types but same number, so cant use variant operators here
            // TODO: Refactor this and the similar blocks below
            if (std::holds_alternative<uint64_t>(vec1->elems[i]) && std::holds_alternative<uint64_t>(vec2->elems[i]))
            {
                elem_result = (uint64_t)(std::get<uint64_t>(vec1->elems[i]) != std::get<uint64_t>(vec2->elems[i]));
            }
            else if (std::holds_alternative<uint64_t>(vec1->elems[i]) &&
                     std::holds_alternative<int64_t>(vec2->elems[i]))
            {
                elem_result =
                    (uint64_t)(std::get<uint64_t>(vec1->elems[i]) != (uint64_t)std::get<int64_t>(vec2->elems[i]));
            }
            else if (std::holds_alternative<int64_t>(vec1->elems[i]) && std::holds_alternative<int64_t>(vec2->elems[i]))
            {
                elem_result = (uint64_t)(std::get<int64_t>(vec1->elems[i]) != std::get<int64_t>(vec2->elems[i]));
            }
            else if (std::holds_alternative<int64_t>(vec1->elems[i]) &&
                     std::holds_alternative<uint64_t>(vec2->elems[i]))
            {
                elem_result =
                    (uint64_t)((uint64_t)std::get<int64_t>(vec1->elems[i]) != std::get<uint64_t>(vec2->elems[i]));
            }
            else
            {
                assertxc(
                    "Could not find valid parameter type combination for Op_INotEqual vector operand");
            }

            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        Value        result;
        const Value& op1 = GetValue(instruction.words[3]);
        const Value& op2 = GetValue(instruction.words[4]);

        if (std::holds_alternative<uint64_t>(op1) && std::holds_alternative<uint64_t>(op2))
        {
            result = (uint64_t)(std::get<uint64_t>(op1) != std::get<uint64_t>(op2));
        }
        else if (std::holds_alternative<uint64_t>(op1) && std::holds_alternative<int64_t>(op2))
        {
            result = (uint64_t)(std::get<uint64_t>(op1) != (uint64_t)std::get<int64_t>(op2));
        }
        else if (std::holds_alternative<int64_t>(op1) && std::holds_alternative<int64_t>(op2))
        {
            result = (uint64_t)(std::get<int64_t>(op1) != std::get<int64_t>(op2));
        }
        else if (std::holds_alternative<int64_t>(op1) && std::holds_alternative<uint64_t>(op2))
        {
            result = (uint64_t)((uint64_t)std::get<int64_t>(op1) != std::get<uint64_t>(op2));
        }
        else
        {
            assertx("Could not find valid parameter type combination for Op_INotEqual");
        }

        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type for Op_IAdd, must be vector or bool");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_IAdd(const Instruction& instruction)
{
    /*
    OpIAdd

    Integer addition of Operand 1 and Operand 2.

    Result Type must be a scalar, vector of integer type or cooperative matrix.

    The type of Operand 1 and Operand 2 must be a scalar or vector of integer type. They must have the same number of
    components as Result Type. They must have the same component width as Result Type.

    The resulting value equals the low-order N bits of the correct result R, where N is the component
    width and R is computed with enough precision to avoid overflow and underflow.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpIAdd);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];

    const Type type = GetTypeByTypeId(type_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        const Value& val_op1 = GetValue(instruction.words[3]);
        const Value& val_op2 = GetValue(instruction.words[4]);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands not of vector type in Op_IAdd");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands not of equal/correct length in Op_IAdd");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            Value elem_result;

            if (std::holds_alternative<uint64_t>(vec1->elems[i]) && std::holds_alternative<uint64_t>(vec2->elems[i]))
            {
                elem_result = (std::get<uint64_t>(vec1->elems[i]) + std::get<uint64_t>(vec2->elems[i]));
            }
            else if (std::holds_alternative<uint64_t>(vec1->elems[i]) &&
                     std::holds_alternative<int64_t>(vec2->elems[i]))
            {
                elem_result = (std::get<uint64_t>(vec1->elems[i]) + std::get<int64_t>(vec2->elems[i]));
            }
            else if (std::holds_alternative<int64_t>(vec1->elems[i]) && std::holds_alternative<int64_t>(vec2->elems[i]))
            {
                elem_result = (std::get<int64_t>(vec1->elems[i]) + std::get<int64_t>(vec2->elems[i]));
            }
            else if (std::holds_alternative<int64_t>(vec1->elems[i]) &&
                     std::holds_alternative<uint64_t>(vec2->elems[i]))
            {
                elem_result = (std::get<int64_t>(vec1->elems[i]) + std::get<uint64_t>(vec2->elems[i]));
            }
            else
            {
                assertx("Could not find valid parameter type combination for Op_IAdd vector operand");
            }

            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Int)
    {
        const Value& op1 = GetValue(instruction.words[3]);
        const Value& op2 = GetValue(instruction.words[4]);

        Value result;
        if (std::holds_alternative<uint64_t>(op1) && std::holds_alternative<uint64_t>(op2))
        {
            result = (std::get<uint64_t>(op1) + std::get<uint64_t>(op2));
        }
        else if (std::holds_alternative<uint64_t>(op1) && std::holds_alternative<int64_t>(op2))
        {
            result = (std::get<uint64_t>(op1) + std::get<int64_t>(op2));
        }
        else if (std::holds_alternative<int64_t>(op1) && std::holds_alternative<int64_t>(op2))
        {
            result = (std::get<int64_t>(op1) + std::get<int64_t>(op2));
        }
        else if (std::holds_alternative<int64_t>(op1) && std::holds_alternative<uint64_t>(op2))
        {
            result = (std::get<int64_t>(op1) + std::get<uint64_t>(op2));
        }
        else
        {
            assertx("Could not find valid parameter type combination for Op_IAdd");
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::CooperativeMatrixKHR)
    {
        uint32_t op1_id = instruction.words[3];
        uint32_t op2_id = instruction.words[4];

        const Type& op1_type = GetTypeByResultId(op1_id);
        const Type& op2_type = GetTypeByResultId(op2_id);
        const Type& result_type = GetTypeByResultId(result_id);

        assertmc(op1_type.kind == Type::Kind::CooperativeMatrixKHR,
                "Op1 must be Cooperative Matrix");
        assertmc(op2_type.kind == Type::Kind::CooperativeMatrixKHR,
                "Op2 must be Cooperative Matrix");
        assertmc(GetTypeByTypeId(op1_type.coopMatrix.component_type_id).kind ==
                GetTypeByTypeId(op2_type.coopMatrix.component_type_id).kind,
                "matrix component type must be same for both operands");

        const Value& op1_val = GetValue(op1_id);
        const Value& op2_val = GetValue(op2_id);

        assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(op1_val),
                "what? op1 is coopMatrix, but does not contain MatrixV");
        assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(op2_val),
                "what? op2 is coopMatrix, but does not contain MatrixV");
        std::shared_ptr<MatrixV> op1_matrix = std::get<std::shared_ptr<MatrixV>>(op1_val);
        std::shared_ptr<MatrixV> op2_matrix = std::get<std::shared_ptr<MatrixV>>(op2_val);
        auto bin_op_add = [](const Value& lhs, const Value& rhs) -> Value
        {
            if (std::holds_alternative<uint64_t>(lhs) && std::holds_alternative<uint64_t>(rhs))
            {
                return std::get<uint64_t>(lhs) + std::get<uint64_t>(rhs);
            }
            else if (std::holds_alternative<uint64_t>(lhs) && std::holds_alternative<int64_t>(rhs))
            {
                return std::get<uint64_t>(lhs) + std::get<int64_t>(rhs);
            }
            else if (std::holds_alternative<int64_t>(lhs) && std::holds_alternative<int64_t>(rhs))
            {
                return std::get<int64_t>(lhs) + std::get<int64_t>(rhs);
            }
            else if (std::holds_alternative<int64_t>(lhs) && std::holds_alternative<uint64_t>(rhs))
            {
                return std::get<int64_t>(lhs) + std::get<uint64_t>(rhs);
            }

            assertx("Could not find valid parameter type combination for Op_IAdd");
        };
        std::shared_ptr<MatrixV> result = MatrixElementWiseOp(op1_matrix, op2_matrix, bin_op_add);

        assertmc(result != nullptr, "OpIAdd failed on cooperative matrix");
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type for Op_IAdd, must be vector, int or cooperative matrix");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
    PropagateBinaryRangeAdd(result_id, instruction.words[3], instruction.words[4]);
    PropagateElementwiseBinaryInvocationDependence(result_id, instruction.words[3], instruction.words[4]);
}

void SPIRVSimulator::Op_ISub(const Instruction& instruction)
{
    /*
    OpISub

    Integer subtraction of Operand 2 from Operand 1.
    Result Type must be a scalar, vector of integer type or Cooperative Matrix.
    The type of Operand 1 and Operand 2 must be a scalar or vector of integer type.
    They must have the same number of components as Result Type. They must have the same component width as Result Type.
    The resulting value equals the low-order N bits of the correct result R, where N is the component width
    and R is computed with enough precision to avoid overflow and underflow.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpISub);

    uint32_t type_id      = instruction.words[1];
    uint32_t result_id    = instruction.words[2];
    uint32_t operand_1_id = instruction.words[3];
    uint32_t operand_2_id = instruction.words[4];

    Type type = GetTypeByTypeId(type_id);

    uint64_t t_flags = SPS_FLAG_IS_ARBITRARY | SPS_FLAG_UNINITIALIZED;

    // If we have a free case, that means we can assume any value, and should take care to avoid some common
    // pitfalls for uninitialized values
    bool free_case = HasFlags(operand_1_id, t_flags) || HasFlags(operand_2_id, t_flags);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        const Value& val_op1 = GetValue(instruction.words[3]);
        const Value& val_op2 = GetValue(instruction.words[4]);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands not of vector type in Op_ISub");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands not of equal/correct length in Op_ISub");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            Value elem_result;

            if (std::holds_alternative<uint64_t>(vec1->elems[i]) && std::holds_alternative<uint64_t>(vec2->elems[i]))
            {
                uint64_t base_value = std::get<uint64_t>(vec1->elems[i]);
                uint64_t sub_value = std::get<uint64_t>(vec2->elems[i]);
                if (free_case)
                {
                    // Avoids wrapping which can lead to really long loops
                    if (base_value < sub_value)
                    {
                        elem_result = (uint64_t)0;
                    }
                    else
                    {
                        elem_result = base_value - sub_value;
                    }
                }
                else
                {
                    elem_result = base_value - sub_value;
                }
            }
            else if (std::holds_alternative<uint64_t>(vec1->elems[i]) &&
                     std::holds_alternative<int64_t>(vec2->elems[i]))
            {
                uint64_t base_value = std::get<uint64_t>(vec1->elems[i]);
                uint64_t sub_value = std::get<int64_t>(vec2->elems[i]);
                if (free_case)
                {
                    // Avoids wrapping which can lead to really long loops
                    if (base_value < sub_value)
                    {
                        elem_result = 0;
                    }
                    else
                    {
                        elem_result = base_value - sub_value;
                    }
                }
                else
                {
                    elem_result = base_value - sub_value;
                }
            }
            else if (std::holds_alternative<int64_t>(vec1->elems[i]) && std::holds_alternative<int64_t>(vec2->elems[i]))
            {
                elem_result = (std::get<int64_t>(vec1->elems[i]) - std::get<int64_t>(vec2->elems[i]));
            }
            else if (std::holds_alternative<int64_t>(vec1->elems[i]) && std::holds_alternative<uint64_t>(vec2->elems[i]))
            {
                elem_result = (std::get<int64_t>(vec1->elems[i]) - std::get<uint64_t>(vec2->elems[i]));
            }
            else
            {
                assertx("Could not find valid parameter type combination for Op_ISub vector operand");
            }

            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Int)
    {
        const Value& op1 = GetValue(instruction.words[3]);
        const Value& op2 = GetValue(instruction.words[4]);

        if (std::holds_alternative<uint64_t>(op1) && std::holds_alternative<uint64_t>(op2))
        {
            uint64_t base_value = std::get<uint64_t>(op1);
            uint64_t sub_value = std::get<uint64_t>(op2);

            uint64_t result;
            if (free_case)
            {
                // Avoids wrapping which can lead to really long loops
                if (base_value < sub_value)
                {
                    result = 0;
                }
                else
                {
                    result = base_value - sub_value;
                }

            }
            else
            {
                result = base_value - sub_value;
            }

            SetValue(result_id, result);
        }
        else if (std::holds_alternative<uint64_t>(op1) && std::holds_alternative<int64_t>(op2))
        {
            uint64_t base_value = std::get<uint64_t>(op1);
            uint64_t sub_value = std::get<int64_t>(op2);
            uint64_t result;
            if (free_case)
            {
                // Avoids wrapping which can lead to really long loops
                if (base_value < sub_value)
                {
                    result = (uint64_t)0;
                }
            }
            else
            {
                result = base_value - sub_value;
            }

            SetValue(result_id, result);
        }
        else if (std::holds_alternative<int64_t>(op1) && std::holds_alternative<int64_t>(op2))
        {
            int64_t result;
            result = (std::get<int64_t>(op1) - std::get<int64_t>(op2));
            SetValue(result_id, result);
        }
        else if (std::holds_alternative<int64_t>(op1) && std::holds_alternative<uint64_t>(op2))
        {
            int64_t result;
            result = (std::get<int64_t>(op1) - std::get<uint64_t>(op2));
            SetValue(result_id, result);
        }
        else
        {
            assertx("Could not find valid parameter type combination for Op_ISub");
        }
    }
    else if (type.kind == Type::Kind::CooperativeMatrixKHR)
    {
        uint32_t op1_id = instruction.words[3];
        uint32_t op2_id = instruction.words[4];

        const Type& op1_type = GetTypeByResultId(op1_id);
        const Type& op2_type = GetTypeByResultId(op2_id);
        const Type& result_type = GetTypeByResultId(result_id);

        assertmc(op1_type.kind == Type::Kind::CooperativeMatrixKHR,
                "Op1 must be Cooperative Matrix");
        assertmc(op2_type.kind == Type::Kind::CooperativeMatrixKHR,
                "Op2 must be Cooperative Matrix");
        const Type& comp_op1_type = GetTypeByTypeId(op1_type.coopMatrix.component_type_id) ;
        const Type& comp_op2_type = GetTypeByTypeId(op2_type.coopMatrix.component_type_id) ;
        const Type& comp_result_type = GetTypeByTypeId(result_type.coopMatrix.component_type_id) ;
        assertmc(comp_op1_type.kind == comp_op2_type.kind && comp_op1_type.kind == Type::Kind::Int,
                "matrix component type must be same for both operands");
        assertmc(comp_result_type.kind == comp_op1_type.kind,
                "result matrix component type must be same as operands");
        assertmc(comp_op1_type.scalar.width == comp_op1_type.scalar.width &&
                comp_op1_type.scalar.width == comp_result_type.scalar.width,
                "matrix component type must be of same bit width for result and operands");

        const Value& op1_val = GetValue(op1_id);
        const Value& op2_val = GetValue(op2_id);

        assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(op1_val),
                "what? op1 is coopMatrix, but does not contain MatrixV");
        assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(op2_val),
                "what? op2 is coopMatrix, but does not contain MatrixV");
        std::shared_ptr<MatrixV> op1_matrix = std::get<std::shared_ptr<MatrixV>>(op1_val);
        std::shared_ptr<MatrixV> op2_matrix = std::get<std::shared_ptr<MatrixV>>(op2_val);
        auto bin_op_sub = [](const Value& lhs, const Value& rhs) -> Value{
            if (std::holds_alternative<uint64_t>(lhs) && std::holds_alternative<uint64_t>(rhs))
            {
                return std::get<uint64_t>(lhs) - std::get<uint64_t>(rhs);
            }
            else if (std::holds_alternative<uint64_t>(lhs) && std::holds_alternative<int64_t>(rhs))
            {
                return std::get<uint64_t>(lhs) - std::get<int64_t>(rhs);
            }
            else if (std::holds_alternative<int64_t>(lhs) && std::holds_alternative<int64_t>(rhs))
            {
                return std::get<int64_t>(lhs) - std::get<int64_t>(rhs);
            }
            else if (std::holds_alternative<int64_t>(lhs) && std::holds_alternative<uint64_t>(rhs))
            {
                return std::get<int64_t>(lhs) - std::get<uint64_t>(rhs);
            }
            assertx("Could not find valid parameter type combination for Op_ISub");
        };
        std::shared_ptr<MatrixV> result = MatrixElementWiseOp(op1_matrix, op2_matrix, bin_op_sub);
        assertmc(result != nullptr, "OpISub: matrices not the same size");
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type for Op_ISub, must be vector or int");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
    PropagateBinaryRangeSub(result_id, instruction.words[3], instruction.words[4]);
    PropagateElementwiseBinaryInvocationDependence(result_id, instruction.words[3], instruction.words[4]);
}

void SPIRVSimulator::Op_LogicalNot(const Instruction& instruction)
{
    /*
    OpLogicalNot

    Result is true if Operand is false. Result is false if Operand is true.
    Result Type must be a scalar or vector of Boolean type.
    The type of Operand must be the same as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpLogicalNot);

    uint32_t type_id    = instruction.words[1];
    uint32_t result_id  = instruction.words[2];
    uint32_t operand_id = instruction.words[3];

    Type         type    = GetTypeByTypeId(type_id);
    const Value& operand = GetValue(operand_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                "Invalid value type, must be vector when using vector type");

        auto vec = std::get<std::shared_ptr<VectorV>>(operand);

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<uint64_t>(vec->elems[i]),
                    "Non-boolean type found in vector operand");
            result_vec->elems.push_back((uint64_t)!(std::get<uint64_t>(vec->elems[i])));
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        Value result;

        assertmc(std::holds_alternative<uint64_t>(operand), "Non-boolean type found in operand");
        result = (uint64_t)!(std::get<uint64_t>(operand));

        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or bool");
    }

    TransferFlags(result_id, operand_id);
}

void SPIRVSimulator::Op_Capability(const Instruction& instruction)
{
    // This is a NOP in our design
    assert(instruction.opcode == spv::Op::OpCapability);
}

void SPIRVSimulator::Op_Extension(const Instruction& instruction)
{
    // This is a NOP in our design (at least for now)
    assert(instruction.opcode == spv::Op::OpExtension);
}

void SPIRVSimulator::Op_MemoryModel(const Instruction& instruction)
{
    // This is a NOP in our design
    assert(instruction.opcode == spv::Op::OpMemoryModel);
}

void SPIRVSimulator::Op_MemoryBarrier(const Instruction& instruction)
{
    /*
    OpMemoryBarrier

    Insert a memory dependency; modeled as a no-op for the simulator since no threaded execution occurs.
    */
    assert(instruction.opcode == spv::Op::OpMemoryBarrier);
}

void SPIRVSimulator::Op_ExecutionMode(const Instruction& instruction)
{
    // Parsed by DeriveActiveComputeLocalSize once the entry point is known.
    assert(instruction.opcode == spv::Op::OpExecutionMode);
}

void SPIRVSimulator::Op_ExecutionModeId(const Instruction& instruction)
{
    // Parsed by DeriveActiveComputeLocalSize once specialization constants are available.
    assert(instruction.opcode == spv::Op::OpExecutionModeId);
}

void SPIRVSimulator::Op_Source(const Instruction& instruction)
{
    // This is a NOP in our design
    assert(instruction.opcode == spv::Op::OpSource);
}

void SPIRVSimulator::Op_SourceExtension(const Instruction& instruction)
{
    // This is a NOP in our design
    assert(instruction.opcode == spv::Op::OpSourceExtension);
}

void SPIRVSimulator::Op_Line(const Instruction& instruction)
{
    // This is a NOP in our design
    assert(instruction.opcode == spv::Op::OpLine);
}

void SPIRVSimulator::Op_Name(const Instruction& instruction)
{
    /*
    OpName

    Assign a name string to another instruction’s Result <id>.
    This has no semantic impact and can safely be removed from a module.

    Target is the Result <id> to assign a name to.
    It can be the Result <id> of any other instruction; a variable, function, type, intermediate result, etc.

    Name is the string to assign.
    */
    assert(instruction.opcode == spv::Op::OpName);

    uint32_t target_id = instruction.words[1];

    std::string label = std::string((char*)(&instruction.words[2]), (instruction.word_count - 2) * 4);
    label.erase(std::find(label.begin(), label.end(), '\0'), label.end());

    if (entry_points_.find(target_id) != entry_points_.end())
    {
        entry_points_[target_id] = label;
    }
}

void SPIRVSimulator::Op_MemberName(const Instruction& instruction)
{
    /*
    OpMemberName

    Assign a name string to a member of a structure type. This has no semantic impact and can safely be removed from a
    module.

    Type is the <id> from an OpTypeStruct instruction.

    Member is the number of the member to assign in the structure.
    The first member is member 0, the next is member 1, …​ Member is an unsigned 32-bit integer.

    Name is the string to assign to the member.
    */
    assert(instruction.opcode == spv::Op::OpMemberName);
    // This is a nop for now, can be used for debugging later but will slow things down
}

void SPIRVSimulator::Op_Decorate(const Instruction& instruction)
{
    /*
    OpDecorate

    Add a Decoration to another <id>.

    Target is the <id> to decorate. It can potentially be any <id> that is a forward reference.
    A set of decorations can be grouped together by having multiple decoration instructions targeting the same
    OpDecorationGroup instruction.

    This instruction is only valid if the Decoration operand is a decoration that takes no Extra Operands, or takes
    Extra Operands that are not <id> operands.
    */
    assert(instruction.opcode == spv::Op::OpDecorate);

    uint32_t        target_id = instruction.words[1];
    spv::Decoration kind      = static_cast<spv::Decoration>(instruction.words[2]);

    std::vector<uint32_t> literals;
    for (uint32_t i = 3; i < instruction.word_count; ++i)
    {
        literals.push_back(instruction.words[i]);
    }

    DecorationInfo info{ kind, std::move(literals) };
    decorators_[target_id].emplace_back(std::move(info));
}

void SPIRVSimulator::Op_MemberDecorate(const Instruction& instruction)
{
    /*
    OpMemberDecorate

    Add a Decoration to a member of a structure type.
    Structure type is the <id> of a type from OpTypeStruct.
    Member is the number of the member to decorate in the type. The first member is member 0, the next is member 1,
    …​

    Note: See OpDecorate for creating groups of decorations for consumption by OpGroupMemberDecorate
    */
    assert(instruction.opcode == spv::Op::OpMemberDecorate);

    uint32_t        structure_type_id = instruction.words[1];
    uint32_t        member_literal    = instruction.words[2];
    spv::Decoration kind              = static_cast<spv::Decoration>(instruction.words[3]);

    std::vector<uint32_t> literals;
    for (uint32_t i = 4; i < instruction.word_count; ++i)
    {
        literals.push_back(instruction.words[i]);
    }

    DecorationInfo info{ kind, std::move(literals) };
    struct_decorators_[structure_type_id][member_literal].emplace_back(std::move(info));
}

void SPIRVSimulator::Op_ArrayLength(const Instruction& instruction)
{
    /*
    OpArrayLength

    Length of a run-time array.
    Result Type must be an OpTypeInt with 32-bit Width and 0 Signedness.

    Structure must be a logical pointer to an OpTypeStruct whose last member is a run-time array.
    Array member is an unsigned 32-bit integer index of the last member of the structure that Structure points to.
    That member’s type must be from OpTypeRuntimeArray.
    */
    assert(instruction.opcode == spv::Op::OpArrayLength);

    uint32_t type_id              = instruction.words[1];
    uint32_t result_id            = instruction.words[2];
    uint32_t structure_pointer_id = instruction.words[3];
    uint32_t literal_array_member = instruction.words[4];

    const Value& structure_pointer_val = GetValue(structure_pointer_id);
    assertmc(std::holds_alternative<PointerV>(structure_pointer_val),
            "OpArrayLength called on non-pointer type");

    PointerV pointer = std::get<PointerV>(structure_pointer_val);

    // Add the array index to the indirection path
    pointer.idx_path.push_back(literal_array_member);

    // Must (and should) be present for any pointer to buffers containing runtime arrays
    uint64_t array_pointer = pointer.pointer_handle;
    size_t   array_offset  = GetPointerOffset(pointer);

    if (array_pointer)
    {
        if (simulation_data_->rt_array_lengths.find(array_pointer) != simulation_data_->rt_array_lengths.end())
        {
            if (simulation_data_->rt_array_lengths[array_pointer].find(array_offset) !=
                simulation_data_->rt_array_lengths[array_pointer].end())
            {
                SetValue(result_id, (uint64_t)simulation_data_->rt_array_lengths[array_pointer][array_offset]);
            }
            else
            {
                if (verbose_)
                {
                    std::cout << "WARNING: Op_ArrayLength called on pointer with no input size set, "
                                 "the user must provide this for correct behaviour"
                              << std::endl;
                    std::cout << "Pointer:" << array_pointer << ", offset: " << array_offset
                              << std::endl;
                }

                SetValue(result_id, (uint64_t)1);
                SetFlags(result_id, SPS_FLAG_UNINITIALIZED | SPS_FLAG_IS_ARBITRARY);
            }
        }
        else
        {
            if (verbose_)
            {
                std::cout << "WARNING: Op_ArrayLength called on pointer with no input size set for "
                             "the given offset, the user must provide this for correct behaviour"
                          << std::endl;
                std::cout << "Pointer:" << array_pointer << ", offset: " << array_offset << std::endl;
            }

            SetValue(result_id, (uint64_t)1);
            SetFlags(result_id, SPS_FLAG_UNINITIALIZED | SPS_FLAG_IS_ARBITRARY);
        }
    }
    else
    {
        if (verbose_)
        {
            std::cout << "WARNING: Op_ArrayLength called on pointer with no raw_pointer value set"
                      << std::endl;
            std::cout << "Pointer:" << array_pointer << ", offset: " << array_offset << std::endl;
        }

        SetValue(result_id, (uint64_t)1);
        SetFlags(result_id, SPS_FLAG_UNINITIALIZED | SPS_FLAG_IS_ARBITRARY);
    }
}

void SPIRVSimulator::Op_SpecConstant(const Instruction& instruction)
{
    /*
    OpSpecConstant

    Declare a new integer-type or floating-point-type scalar specialization constant.
    Result Type must be a scalar integer type or floating-point type.
    Value is the bit pattern for the default value of the constant. Types 32 bits wide or smaller take one word.
    Larger types take multiple words, with low-order words appearing first.
    This instruction can be specialized to become an OpConstant instruction.

    See Specialization.
    */
    assert(instruction.opcode == spv::Op::OpSpecConstant);

    uint32_t result_id = instruction.words[2];
    assertmc(HasDecorator(result_id, spv::Decoration::DecorationSpecId),
            "Op_SpecConstant type is not decorated with SpecId");

    Op_Constant(instruction);
}

void SPIRVSimulator::Op_SpecConstantFalse(const Instruction& instruction)
{
    /*
    OpSpecConstantFalse

    Declare a Boolean-type scalar specialization constant with a default value of false.

    This instruction can be specialized to become either an OpConstantTrue or OpConstantFalse instruction.

    Result Type must be the scalar Boolean type.

    See Specialization.
    */
    assert(instruction.opcode == spv::Op::OpSpecConstantFalse);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    const Type& type   = GetTypeByTypeId(type_id);

    assertmc(HasDecorator(result_id, spv::Decoration::DecorationSpecId),
            "Op_SpecConstantFalse type is not decorated with SpecId");
    assertmc(type.kind == Type::Kind::BoolT,
             "Op_SpecConstantFalse result type must be Bool");

    uint32_t spec_id = GetDecoratorLiteral(result_id, spv::Decoration::DecorationSpecId);
    if (const std::byte* raw_spec_const_data = FindSpecializationOverrideData(spec_id))
    {
        std::vector<uint32_t> buffer_data;
        ReadWords(raw_spec_const_data, type_id, buffer_data);

        const uint32_t* buffer_pointer = buffer_data.data();
        SetValue(result_id, MakeScalar(type_id, buffer_pointer));
    }
    else
    {
        SetValue(result_id, (uint64_t)0);
    }

    SetConstantInvocationDependence(result_id);
}

void SPIRVSimulator::Op_SpecConstantTrue(const Instruction& instruction)
{
    /*
    OpSpecConstantTrue

    Declare a Boolean-type scalar specialization constant with a default value of true.

    This instruction can be specialized to become either an OpConstantTrue or OpConstantFalse instruction.

    Result Type must be the scalar Boolean type.

    See Specialization.
    */
    assert(instruction.opcode == spv::Op::OpSpecConstantTrue);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    const Type& type   = GetTypeByTypeId(type_id);

    assertmc(HasDecorator(result_id, spv::Decoration::DecorationSpecId),
            "Op_SpecConstantFalse type is not decorated with SpecId");
    assertmc(type.kind == Type::Kind::BoolT,
             "Op_SpecConstantTrue result type must be Bool");

    uint32_t spec_id = GetDecoratorLiteral(result_id, spv::Decoration::DecorationSpecId);
    if (const std::byte* raw_spec_const_data = FindSpecializationOverrideData(spec_id))
    {
        std::vector<uint32_t> buffer_data;
        ReadWords(raw_spec_const_data, type_id, buffer_data);

        const uint32_t* buffer_pointer = buffer_data.data();
        SetValue(result_id, MakeScalar(type_id, buffer_pointer));
    }
    else
    {
        SetValue(result_id, (uint64_t)1);
    }

    SetConstantInvocationDependence(result_id);
}

void SPIRVSimulator::Op_SpecConstantOp(const Instruction& instruction)
{
    /*
    OpSpecConstantOp

    Declare a new specialization constant that results from doing an operation.
    Result Type must be the type required by the Result Type of Opcode.

    Opcode is an unsigned 32-bit integer. It must equal one of the following opcodes.
    OpSConvert, OpUConvert (missing before version 1.4), OpFConvert
    OpSNegate, OpNot, OpIAdd, OpISub
    OpIMul, OpUDiv, OpSDiv, OpUMod, OpSRem, OpSMod
    OpShiftRightLogical, OpShiftRightArithmetic, OpShiftLeftLogical
    OpBitwiseOr, OpBitwiseXor, OpBitwiseAnd
    OpVectorShuffle, OpCompositeExtract, OpCompositeInsert
    OpLogicalOr, OpLogicalAnd, OpLogicalNot,
    OpLogicalEqual, OpLogicalNotEqual
    OpSelect
    OpIEqual, OpINotEqual
    OpULessThan, OpSLessThan
    OpUGreaterThan, OpSGreaterThan
    OpULessThanEqual, OpSLessThanEqual
    OpUGreaterThanEqual, OpSGreaterThanEqual

    If the Shader capability was declared, OpQuantizeToF16 is also valid.

    If the Kernel capability was declared, the following opcodes are also valid:
    OpConvertFToS, OpConvertSToF
    OpConvertFToU, OpConvertUToF
    OpUConvert, OpConvertPtrToU, OpConvertUToPtr
    OpGenericCastToPtr, OpPtrCastToGeneric, OpBitcast
    OpFNegate, OpFAdd, OpFSub, OpFMul, OpFDiv, OpFRem, OpFMod
    OpAccessChain, OpInBoundsAccessChain
    OpPtrAccessChain, OpInBoundsPtrAccessChain

    Operands are the operands required by opcode, and satisfy the semantics of opcode.
    In addition, all Operands that are <id>s must be either:
    - the <id>s of other constant instructions, or
    - OpUndef, when allowed by opcode, or
    - for the AccessChain named opcodes, their Base is allowed to be a global (module scope) OpVariable instruction.

    See Specialization.
    */
    assert(instruction.opcode == spv::Op::OpSpecConstantOp);

    uint32_t result_id = instruction.words[2];

    // TODO: Double check this after thoroughly reading the spec.
    if (spec_instructions_.find(result_id) == spec_instructions_.end())
    {
        uint32_t type_id = instruction.words[1];
        uint32_t opcode  = instruction.words[3];

        auto& spec_instr_words = spec_instr_words_[result_id];

        Instruction spec_instruction;
        spec_instruction.opcode     = (spv::Op)opcode;
        spec_instruction.word_count = instruction.words.size() - 1;

        uint32_t header_word = (spec_instruction.word_count << kWordCountShift) | spec_instruction.opcode;
        spec_instr_words.push_back(header_word);
        spec_instr_words.push_back(type_id);
        spec_instr_words.push_back(result_id);

        for (uint32_t operand_index = 4; operand_index < instruction.word_count; ++operand_index)
        {
            spec_instr_words.push_back(instruction.words[operand_index]);
        }

        spec_instruction.words        = std::span<const uint32_t>{ spec_instr_words.data(), spec_instr_words.size() };
        spec_instructions_[result_id] = spec_instruction;
    }

    if (verbose_)
    {
        PrintInstruction(spec_instructions_[result_id]);
    }

    ExecuteInstruction(spec_instructions_[result_id]);
}

void SPIRVSimulator::Op_SpecConstantComposite(const Instruction& instruction)
{
    /*
    OpSpecConstantComposite

    Declare a new composite specialization constant.
    Result Type must be a composite type, whose top-level members/elements/components/columns have the
    same type as the types of the Constituents. The ordering must be the same between the top-level types in Result Type
    and the Constituents. Constituents become members of a structure, or elements of an array, or components of a
    vector, or columns of a matrix. There must be exactly one Constituent for each top-level
    member/element/component/column of the result. The Constituents must appear in the order needed by the definition of
    the type of the result. The Constituents must be the <id> of other specialization constants, constant declarations,
    or an OpUndef. This instruction will be specialized to an OpConstantComposite instruction.

    See Specialization.
    */
    assert(instruction.opcode == spv::Op::OpSpecConstantComposite);
    Op_ConstantComposite(instruction);
}

void SPIRVSimulator::Op_UGreaterThanEqual(const Instruction& instruction)
{
    /*
    OpUGreaterThanEqual

    Unsigned-integer comparison if Operand 1 is greater than or equal to Operand 2.
    Result Type must be a scalar or vector of Boolean type.
    The type of Operand 1 and Operand 2 must be a scalar or vector of integer type. They must have the same component
    width, and they must have the same number of components as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpUGreaterThanEqual);

    uint32_t type_id     = instruction.words[1];
    uint32_t result_id   = instruction.words[2];
    uint32_t operand1_id = instruction.words[3];
    uint32_t operand2_id = instruction.words[4];

    Type         type    = GetTypeByTypeId(type_id);
    const Value& val_op1 = GetValue(operand1_id);
    const Value& val_op2 = GetValue(operand2_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands set to be vector type in Op_UGreaterThanEqual, but they are not, illegal "
                "input parameters");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length in Op_UGreaterThanEqual");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<uint64_t>(vec1->elems[i]) &&
                        std::holds_alternative<uint64_t>(vec1->elems[i]),
                    "Found non-unsigned integer operand in Op_UGreaterThanEqual vector operands");

            Value elem_result = (uint64_t)(std::get<uint64_t>(vec1->elems[i]) >= std::get<uint64_t>(vec2->elems[i]));
            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        Value result = (uint64_t)(std::get<uint64_t>(val_op1) >= std::get<uint64_t>(val_op2));
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type in Op_UGreaterThanEqual, must be vector or bool");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_Phi(const Instruction& instruction)
{
    /*

    OpPhi

    The SSA phi function.
    The result is selected based on control flow: If control reached the current block from Parent i, Result Id gets
    the value that Variable i had at the end of Parent i.

    Result Type can be any type except OpTypeVoid.

    Operands are a sequence of pairs: (Variable 1, Parent 1 block), (Variable 2, Parent 2 block), …​
    Each Parent i block is the label of an immediate predecessor in the CFG of the current block.
    There must be exactly one Parent i for each parent block of the current block in the CFG.
    If Parent i is reachable in the CFG and Variable i is defined in a block, that defining block must dominate Parent
    i. All Variables must have a type matching Result Type.

    Within a block, this instruction must appear before all non-OpPhi instructions (except for OpLine and OpNoLine,
    which can be mixed with OpPhi).
    */
    assert(instruction.opcode == spv::Op::OpPhi);

    // uint32_t type_id = instruction.words[1];
    uint32_t result_id = instruction.words[2];

    for (uint32_t operand_index = 3; operand_index < instruction.word_count; operand_index += 2)
    {
        uint32_t variable_id = instruction.words[operand_index];
        uint64_t block_id    = instruction.words[operand_index + 1];

        if (block_id == prev_block_id_)
        {
            SetValue(result_id, GetValue(variable_id));
            TransferFlags(result_id, variable_id);
            CopyNonFlagValueMetadata(result_id, variable_id);

            bool changed_trace_state = false;
            auto stored_it = values_stored_.find(variable_id);
            if (stored_it != values_stored_.end())
            {
                StoredValueRecord stored_value = stored_it->second;
                values_stored_[result_id] = std::move(stored_value);
                changed_trace_state = true;
            }
            else if (values_stored_.erase(result_id) != 0)
            {
                changed_trace_state = true;
            }

            if (changed_trace_state)
            {
                InvalidateDataSourceTraceCache();
            }

            return;
        }
    }

    assertxc("Op_Phi failed to find a valid source block ID, something is broken in the control flow "
            "handling.");
}

void SPIRVSimulator::Op_ConvertUToF(const Instruction& instruction)
{
    /*
    OpConvertUToF

    Convert value numerically from unsigned integer to floating point.
    Result Type must be a scalar or vector of floating-point type.
    Unsigned Value must be a scalar or vector of integer type. It must have the same number of components as Result
    Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpConvertUToF);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t value_id  = instruction.words[3];

    const Type& type = GetTypeByTypeId(type_id);

    if (type.kind == Type::Kind::CooperativeMatrixKHR)
    {
        const Type& val_type = GetTypeByResultId(value_id);
        const Value& val_op = GetValue(value_id);

        assertmc(val_type.kind == Type::Kind::CooperativeMatrixKHR &&
            std::holds_alternative<std::shared_ptr<MatrixV>>(val_op),
            "Operand set to be matrix type in OpConvertUToF, but it is not, illegal input parameters");
        const Type& comp_type = GetTypeByTypeId(val_type.coopMatrix.component_type_id);
        const Type& result_comp_type = GetTypeByTypeId(type.coopMatrix.component_type_id);
        assertmc(comp_type.kind == Type::Kind::Int && comp_type.scalar.is_signed == false,
                "Operand matrix does not contain unsinged scalars");
        assertmc(result_comp_type.kind == Type::Kind::Float,
                "Result matrix does not contain floats");
        uint64_t val_col_count = std::get<uint64_t>(GetValue(val_type.coopMatrix.col_count_id));
        uint64_t val_row_count = std::get<uint64_t>(GetValue(val_type.coopMatrix.row_count_id));
        assertmc(std::get<uint64_t>(GetValue(type.coopMatrix.col_count_id)) == val_col_count,
                "operand and result matrix size mismatch - columns");
        assertmc(std::get<uint64_t>(GetValue(type.coopMatrix.row_count_id)) == val_row_count,
                "operand and result matrix size mismatch - rows");

        std::shared_ptr<MatrixV> src_mat = std::get<std::shared_ptr<MatrixV>>(val_op);
        std::shared_ptr<MatrixV> result = std::make_shared<MatrixV>();
        result->cols.reserve(val_col_count);
        for ( size_t col = 0; col < val_col_count; ++col)
        {
            std::shared_ptr<VectorV> src_col = std::get<std::shared_ptr<VectorV>>(src_mat->cols[col]);
            std::shared_ptr<VectorV> res_col = std::make_shared<VectorV>();
            res_col->elems.reserve(val_row_count);
            for (size_t row = 0; row < val_row_count; ++row)
            {
                    uint64_t element = std::get<uint64_t>(src_col->elems[row]);
                    res_col->elems.push_back((double)element);

            }
            result->cols.push_back(res_col);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        const Value& val_op = GetValue(value_id);

        assertmc(
            std::holds_alternative<std::shared_ptr<VectorV>>(val_op),
            "Operand set to be vector type in OpConvertUToF, but it is not, illegal input parameters");

        auto vec = std::get<std::shared_ptr<VectorV>>(val_op);

        assertmc(vec->elems.size() == type.vector.elem_count,
                "Operands are vector type but not of valid length in OpConvertUToF");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<uint64_t>(vec->elems[i]),
                    "Found non-unsigned integer operand in OpConvertUToF vector operands");

            Value elem_result = (double)std::get<uint64_t>(vec->elems[i]);

            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Float)
    {
        const Value& op = GetValue(value_id);

        assertmc(std::holds_alternative<uint64_t>(op),
                "Found non-unsigned integer operand in OpConvertUToF");

        Value result = (double)std::get<uint64_t>(op);
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid return type in OpConvertUToF, must be vector or float");
    }

    TransferFlags(result_id, instruction.words[3]);
}

void SPIRVSimulator::Op_ConvertSToF(const Instruction& instruction)
{
    /*
    OpConvertSToF

    Convert value numerically from signed integer to floating point.
    Result Type must be a scalar or vector of floating-point type.
    Signed Value must be a scalar or vector of integer type.
    It must have the same number of components as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpConvertSToF);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t value_id  = instruction.words[3];

    const Type& type = GetTypeByTypeId(type_id);

    if (type.kind == Type::Kind::CooperativeMatrixKHR)
    {
        const Type& val_type = GetTypeByResultId(value_id);
        const Value& val_op = GetValue(value_id);

        assertmc(val_type.kind == Type::Kind::CooperativeMatrixKHR &&
            std::holds_alternative<std::shared_ptr<MatrixV>>(val_op),
            "Operand set to be matrix type in OpConvertSToF, but it is not, illegal input parameters");
        const Type& comp_type = GetTypeByTypeId(val_type.coopMatrix.component_type_id);
        const Type& result_comp_type = GetTypeByTypeId(type.coopMatrix.component_type_id);
        assertmc(comp_type.kind == Type::Kind::Int && comp_type.scalar.is_signed == true,
                "Operand matrix does not contain singed scalars");
        assertmc(result_comp_type.kind == Type::Kind::Float,
                "Result matrix does not contain floats");
        uint64_t val_col_count = std::get<uint64_t>(GetValue(val_type.coopMatrix.col_count_id));
        uint64_t val_row_count = std::get<uint64_t>(GetValue(val_type.coopMatrix.row_count_id));
        assertmc(std::get<uint64_t>(GetValue(type.coopMatrix.col_count_id)) == val_col_count,
                "operand and result matrix size mismatch - columns");
        assertmc(std::get<uint64_t>(GetValue(type.coopMatrix.row_count_id)) == val_row_count,
                "operand and result matrix size mismatch - rows");

        std::shared_ptr<MatrixV> src_mat = std::get<std::shared_ptr<MatrixV>>(val_op);
        std::shared_ptr<MatrixV> result = std::make_shared<MatrixV>();
        result->cols.reserve(val_col_count);
        for ( size_t col = 0; col < val_col_count; ++col)
        {
            std::shared_ptr<VectorV> src_col = std::get<std::shared_ptr<VectorV>>(src_mat->cols[col]);
            std::shared_ptr<VectorV> res_col = std::make_shared<VectorV>();
            res_col->elems.reserve(val_row_count);
            for (size_t row = 0; row < val_row_count; ++row)
            {
                    int64_t element = std::get<int64_t>(src_col->elems[row]);
                    res_col->elems.push_back((double)element);

            }
            result->cols.push_back(res_col);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        const Value& val_op = GetValue(value_id);
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op),
                "Operand set to be vector type in Op_ConvertSToF, but it is not, illegal input "
                "parameters");

        auto vec = std::get<std::shared_ptr<VectorV>>(val_op);

        assertmc(vec->elems.size() == type.vector.elem_count,
                "Operands are vector type but not of valid length in Op_ConvertSToF");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<int64_t>(vec->elems[i]),
                    "Found non-signed integer operand in Op_ConvertSToF vector operands");

            Value elem_result = (double)std::get<int64_t>(vec->elems[i]);

            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Float)
    {
        const Value& op = GetValue(value_id);

        assertmc(std::holds_alternative<int64_t>(op),
                "Found non-signed integer operand in Op_ConvertSToF");

        Value result = (double)std::get<int64_t>(op);
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type in Op_ConvertSToF, must be vector or float");
    }

    TransferFlags(result_id, instruction.words[3]);
}

void SPIRVSimulator::Op_FDiv(const Instruction& instruction)
{
    /*
    OpFDiv

    Floating-point division of Operand 1 divided by Operand 2.

    Result Type must be a scalar or vector of floating-point type.
    The types of Operand 1 and Operand 2 both must be the same as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpFDiv);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];

    const Type& type = GetTypeByTypeId(type_id);

    if (type.kind == Type::Kind::CooperativeMatrixKHR)
    {
        uint32_t op1_id = instruction.words[3];
        uint32_t op2_id = instruction.words[4];

        const Type& op1_type = GetTypeByResultId(op1_id);
        const Type& op2_type = GetTypeByResultId(op2_id);
        const Type& result_type = GetTypeByResultId(result_id);

        assertmc(op1_type.kind == Type::Kind::CooperativeMatrixKHR,
                "Op1 must be Cooperative Matrix");
        assertmc(op2_type.kind == Type::Kind::CooperativeMatrixKHR,
                "Op2 must be Cooperative Matrix");
        assertmc(GetTypeByTypeId(op1_type.coopMatrix.component_type_id).kind ==
                GetTypeByTypeId(op2_type.coopMatrix.component_type_id).kind &&
                GetTypeByTypeId(op1_type.coopMatrix.component_type_id).kind == Type::Kind::Float,
                "matrix component type must be same for both operands and Float");

        const Value& op1_val = GetValue(op1_id);
        const Value& op2_val = GetValue(op2_id);

        assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(op1_val),
                "what? op1 is coopMatrix, but does not contain MatrixV");
        assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(op2_val),
                "what? op2 is coopMatrix, but does not contain MatrixV");
        std::shared_ptr<MatrixV> op1_matrix = std::get<std::shared_ptr<MatrixV>>(op1_val);
        std::shared_ptr<MatrixV> op2_matrix = std::get<std::shared_ptr<MatrixV>>(op2_val);

        auto bin_op_div = [](const Value& lhs, const Value& rhs) -> Value {
            double rh = std::get<double>(rhs);
            if (rh == 0)
            {
                rh = 1;
            }
            return std::get<double>(lhs) / rh;
        };

        std::shared_ptr<MatrixV> result = MatrixElementWiseOp(op1_matrix, op2_matrix, bin_op_div);
        assertmc(result != nullptr, "OpFDiv failed on cooperative Matrix");

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        const Value& val_op1 = GetValue(instruction.words[3]);
        const Value& val_op2 = GetValue(instruction.words[4]);

        assertmc(
            (std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
             std::holds_alternative<std::shared_ptr<VectorV>>(val_op2)),
            "Operands set to be vector type in Op_FDiv, but they are not, illegal input parameters");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length in Op_FDiv");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            Value elem_result;

            assertmc(std::holds_alternative<double>(vec1->elems[i]) && std::holds_alternative<double>(vec2->elems[i]),
                    "Found non-floating point operand in Op_FDiv vector operands");

            elem_result = std::get<double>(vec1->elems[i]) / std::get<double>(vec2->elems[i]);

            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Float)
    {
        const Value& op1 = GetValue(instruction.words[3]);
        const Value& op2 = GetValue(instruction.words[4]);

        Value result;
        assertmc(std::holds_alternative<double>(op1) && std::holds_alternative<double>(op2),
                "Found non-floating point operand in Op_FDiv");

        result = std::get<double>(op1) / std::get<double>(op2);

        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type for Op_FDiv, must be vector or float");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_Fwidth(const Instruction& instruction)
{
    /*
    OpFwidth

    Result is the same as computing the sum of the absolute values of OpDPdx and OpDPdy on P.
    An invocation will not execute a dynamic instance of this instruction (X') until all invocations in its derivative group have executed all dynamic instances that are program-ordered before X'.
    Result Type must be a scalar or vector of floating-point type using the IEEE 754 encoding. The component width must be 32 bits.
    The type of P must be the same as Result Type. P is the value to take the derivative of.

    This instruction is only valid in the Fragment Execution Model.
    */
    assert(instruction.opcode == spv::Op::OpFwidth);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t p_id      = instruction.words[3];

    const Type& type = GetTypeByTypeId(type_id);
    if (type.kind == Type::Kind::Vector)
    {
        const Type& elem_type = GetTypeByTypeId(type.vector.elem_type_id);
        assertmc(elem_type.kind == Type::Kind::Float,
                "OpFwidth vector element type must be float");
    }
    else
    {
        assertmc(type.kind == Type::Kind::Float, "OpFwidth result type must be float");
    }

    SetValue(result_id, MakeDefault(type_id));
    SetIsArbitrary(result_id);
    TransferFlags(result_id, p_id);
}

void SPIRVSimulator::Op_DPdx(const Instruction& instruction)
{
    /*
    OpDPdx

    Derivative in x direction. We cannot compute derivatives with a single invocation,
    so return an arbitrary value of the correct type.
    */
    assert(instruction.opcode == spv::Op::OpDPdx);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t p_id      = instruction.words[3];

    const Type& type = GetTypeByTypeId(type_id);
    if (type.kind == Type::Kind::Vector)
    {
        const Type& elem_type = GetTypeByTypeId(type.vector.elem_type_id);
        assertmc(elem_type.kind == Type::Kind::Float,
                "OpDPdx/OpDPdy vector element type must be float");
    }
    else
    {
        assertmc(type.kind == Type::Kind::Float,
                "OpDPdx/OpDPdy result type must be float");
    }

    SetValue(result_id, MakeDefault(type_id));
    SetIsArbitrary(result_id);
    TransferFlags(result_id, p_id);
}

void SPIRVSimulator::Op_DPdy(const Instruction& instruction)
{
    /*
    OpDPdy

    Derivative in y direction. We cannot compute derivatives with a single invocation,
    so return an arbitrary value of the correct type.
    */
    assert(instruction.opcode == spv::Op::OpDPdy);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t p_id      = instruction.words[3];

    const Type& type = GetTypeByTypeId(type_id);
    if (type.kind == Type::Kind::Vector)
    {
        const Type& elem_type = GetTypeByTypeId(type.vector.elem_type_id);
        assertmc(elem_type.kind == Type::Kind::Float,
                "OpDPdx/OpDPdy vector element type must be float");
    }
    else
    {
        assertmc(type.kind == Type::Kind::Float,
                "OpDPdx/OpDPdy result type must be float");
    }

    SetValue(result_id, MakeDefault(type_id));
    SetIsArbitrary(result_id);
    TransferFlags(result_id, p_id);
}

void SPIRVSimulator::Op_DPdxFine(const Instruction& instruction)
{
    /*
    OpDPdxFine

    Fine derivative in x direction. Treated as arbitrary in this simulator.
    */
    assert(instruction.opcode == spv::Op::OpDPdxFine);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t p_id      = instruction.words[3];

    const Type& type = GetTypeByTypeId(type_id);
    if (type.kind == Type::Kind::Vector)
    {
        const Type& elem_type = GetTypeByTypeId(type.vector.elem_type_id);
        assertmc(elem_type.kind == Type::Kind::Float,
                "OpDPdx/OpDPdy vector element type must be float");
    }
    else
    {
        assertmc(type.kind == Type::Kind::Float,
                "OpDPdx/OpDPdy result type must be float");
    }

    SetValue(result_id, MakeDefault(type_id));
    SetIsArbitrary(result_id);
    TransferFlags(result_id, p_id);
}

void SPIRVSimulator::Op_DPdyFine(const Instruction& instruction)
{
    /*
    OpDPdyFine

    Fine derivative in y direction. Treated as arbitrary in this simulator.
    */
    assert(instruction.opcode == spv::Op::OpDPdyFine);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t p_id      = instruction.words[3];

    const Type& type = GetTypeByTypeId(type_id);
    if (type.kind == Type::Kind::Vector)
    {
        const Type& elem_type = GetTypeByTypeId(type.vector.elem_type_id);
        assertmc(elem_type.kind == Type::Kind::Float,
                "OpDPdx/OpDPdy vector element type must be float");
    }
    else
    {
        assertmc(type.kind == Type::Kind::Float,
                "OpDPdx/OpDPdy result type must be float");
    }

    SetValue(result_id, MakeDefault(type_id));
    SetIsArbitrary(result_id);
    TransferFlags(result_id, p_id);
}

void SPIRVSimulator::Op_DPdxCoarse(const Instruction& instruction)
{
    /*
    OpDPdxCoarse

    Coarse derivative in x direction. Treated as arbitrary in this simulator.
    */
    assert(instruction.opcode == spv::Op::OpDPdxCoarse);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t p_id      = instruction.words[3];

    const Type& type = GetTypeByTypeId(type_id);
    if (type.kind == Type::Kind::Vector)
    {
        const Type& elem_type = GetTypeByTypeId(type.vector.elem_type_id);
        assertmc(elem_type.kind == Type::Kind::Float,
                "OpDPdx/OpDPdy vector element type must be float");
    }
    else
    {
        assertmc(type.kind == Type::Kind::Float,
                "OpDPdx/OpDPdy result type must be float");
    }

    SetValue(result_id, MakeDefault(type_id));
    SetIsArbitrary(result_id);
    TransferFlags(result_id, p_id);
}

void SPIRVSimulator::Op_DPdyCoarse(const Instruction& instruction)
{
    /*
    OpDPdyCoarse

    Coarse derivative in y direction. Treated as arbitrary in this simulator.
    */
    assert(instruction.opcode == spv::Op::OpDPdyCoarse);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t p_id      = instruction.words[3];

    const Type& type = GetTypeByTypeId(type_id);
    if (type.kind == Type::Kind::Vector)
    {
        const Type& elem_type = GetTypeByTypeId(type.vector.elem_type_id);
        assertmc(elem_type.kind == Type::Kind::Float,
                "OpDPdx/OpDPdy vector element type must be float");
    }
    else
    {
        assertmc(type.kind == Type::Kind::Float,
                "OpDPdx/OpDPdy result type must be float");
    }

    SetValue(result_id, MakeDefault(type_id));
    SetIsArbitrary(result_id);
    TransferFlags(result_id, p_id);
}

void SPIRVSimulator::Op_FSub(const Instruction& instruction)
{
    /*
    OpFSub

    Floating-point subtraction of Operand 2 from Operand 1.
    Result Type must be a scalar or vector of floating-point type.
    The types of Operand 1 and Operand 2 both must be the same as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpFSub);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];

    const Type& type = GetTypeByTypeId(type_id);

    if (type.kind == Type::Kind::CooperativeMatrixKHR)
    {
        uint32_t op1_id = instruction.words[3];
        uint32_t op2_id = instruction.words[4];

        const Type& op1_type = GetTypeByResultId(op1_id);
        const Type& op2_type = GetTypeByResultId(op2_id);
        const Type& result_type = GetTypeByResultId(result_id);

        assertmc(op1_type.kind == Type::Kind::CooperativeMatrixKHR,
                "Op1 must be Cooperative Matrix");
        assertmc(op2_type.kind == Type::Kind::CooperativeMatrixKHR,
                "Op2 must be Cooperative Matrix");
        assertmc(GetTypeByTypeId(op1_type.coopMatrix.component_type_id).kind ==
                GetTypeByTypeId(op2_type.coopMatrix.component_type_id).kind &&
                GetTypeByTypeId(op1_type.coopMatrix.component_type_id).kind == Type::Kind::Float,
                "matrix component type must be same for both operands and Float");

        const Value& op1_val = GetValue(op1_id);
        const Value& op2_val = GetValue(op2_id);

        assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(op1_val),
                "what? op1 is coopMatrix, but does not contain MatrixV");
        assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(op2_val),
                "what? op2 is coopMatrix, but does not contain MatrixV");
        std::shared_ptr<MatrixV> op1_matrix = std::get<std::shared_ptr<MatrixV>>(op1_val);
        std::shared_ptr<MatrixV> op2_matrix = std::get<std::shared_ptr<MatrixV>>(op2_val);

        auto bin_op_div = [](const Value& lhs, const Value& rhs) -> Value {
            return std::get<double>(lhs) - std::get<double>(rhs);
        };

        std::shared_ptr<MatrixV> result = MatrixElementWiseOp(op1_matrix, op2_matrix, bin_op_div);
        assertmc(result != nullptr, "OpFSub failed on cooperative Matrix");

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        const Value& val_op1 = GetValue(instruction.words[3]);
        const Value& val_op2 = GetValue(instruction.words[4]);

        assertmc(
            std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
            "Operands set to be vector type in Op_FSub, but they are not, illegal input parameters");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length in Op_FSub");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            Value elem_result;

            assertmc(std::holds_alternative<double>(vec1->elems[i]) && std::holds_alternative<double>(vec2->elems[i]),
                    "Found non-floating point operand in Op_FSub vector operands");

            elem_result = std::get<double>(vec1->elems[i]) - std::get<double>(vec2->elems[i]);

            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Float)
    {
        const Value& op1 = GetValue(instruction.words[3]);
        const Value& op2 = GetValue(instruction.words[4]);

        Value result;
        assertmc(std::holds_alternative<double>(op1) && std::holds_alternative<double>(op2),
                "Found non-floating point operand in Op_FSub");

        result = std::get<double>(op1) - std::get<double>(op2);

        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type for Op_FSub, must be vector or float");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_VectorTimesScalar(const Instruction& instruction)
{
    /*
    OpVectorTimesScalar

    Scale a floating-point vector.
    Result Type must be a vector of floating-point type.
    The type of Vector must be the same as Result Type. Each component of Vector is multiplied by Scalar.

    Scalar must have the same type as the Component Type in Result Type.
    */
    assert(instruction.opcode == spv::Op::OpVectorTimesScalar);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t vector_id = instruction.words[3];
    uint32_t scalar_id = instruction.words[4];

    const Type& type = GetTypeByTypeId(type_id);

    Value result     = std::make_shared<VectorV>();
    auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

    const Value& vec_operand = GetValue(vector_id);
    assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(vec_operand),
            "Found non-vector operand in Op_VectorTimesScalar");
    auto vec = std::get<std::shared_ptr<VectorV>>(vec_operand);

    const Value& scalar_operand = GetValue(scalar_id);
    assertmc(std::holds_alternative<double>(scalar_operand),
            "Found non-floating point operand in Op_VectorTimesScalar");
    double scalar_value = std::get<double>(scalar_operand);

    for (uint32_t i = 0; i < type.vector.elem_count; ++i)
    {
        Value elem_result;

        assertmc(std::holds_alternative<double>(vec->elems[i]),
                "Found non-floating point operand in Op_VectorTimesScalar vector operands");

        elem_result = std::get<double>(vec->elems[i]) * scalar_value;

        result_vec->elems.push_back(elem_result);
    }

    SetValue(result_id, result);

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_SLessThan(const Instruction& instruction)
{
    /*
    OpSLessThan

    Signed-integer comparison if Operand 1 is less than Operand 2.
    Result Type must be a scalar or vector of Boolean type.
    The type of Operand 1 and Operand 2 must be a scalar or vector of integer type.
    They must have the same component width, and they must have the same number of components as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpSLessThan);

    // No explicit requirement for ints to be signed? Assume they have to be for now (but detect if they aint)
    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];

    const Type& type = GetTypeByTypeId(type_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        const Value& val_op1 = GetValue(instruction.words[3]);
        const Value& val_op2 = GetValue(instruction.words[4]);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands set to be vector type in Op_SLessThan, but they are not, illegal input "
                "parameters");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length in Op_SLessThan");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            Value elem_result;

            assertmc(std::holds_alternative<int64_t>(vec1->elems[i]) && std::holds_alternative<int64_t>(vec2->elems[i]),
                    "Found non-signed integer operand in Op_SLessThan vector operands");

            elem_result = (uint64_t)(std::get<int64_t>(vec1->elems[i]) < std::get<int64_t>(vec2->elems[i]));

            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        const Value& op1 = GetValue(instruction.words[3]);
        const Value& op2 = GetValue(instruction.words[4]);

        Value result;
        assertmc(std::holds_alternative<int64_t>(op1) && std::holds_alternative<int64_t>(op2),
                "Found non-signed integer operand in Op_SLessThan");

        result = (uint64_t)(std::get<int64_t>(op1) < std::get<int64_t>(op2));

        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type for Op_SLessThan, must be vector or bool");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_Dot(const Instruction& instruction)
{
    /*
    OpDot

    Dot product of Vector 1 and Vector 2.
    Result Type must be a floating-point type scalar.
    Vector 1 and Vector 2 must be vectors of the same type, and their component type must be Result Type.
    */
    assert(instruction.opcode == spv::Op::OpDot);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];

    const Type& type = GetTypeByTypeId(type_id);

    if (type.kind == Type::Kind::Float)
    {
        double result = 0.0;

        const Value& val_op1 = GetValue(instruction.words[3]);
        const Value& val_op2 = GetValue(instruction.words[4]);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands not of vector type in Op_Dot");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc(vec1->elems.size() == vec2->elems.size(),
                "Operands not of equal/correct length in Op_Dot");

        for (uint32_t i = 0; i < vec1->elems.size(); ++i)
        {
            assertmc(std::holds_alternative<double>(vec1->elems[i]) && std::holds_alternative<double>(vec2->elems[i]),
                    "Found non-floating point operand in Op_Dot vector operands");

            result += std::get<double>(vec1->elems[i]) * std::get<double>(vec2->elems[i]);
        }

        Value val_result = result;
        SetValue(result_id, val_result);
    }
    else
    {
        assertxc("Invalid result type for Op_Dot, must be float");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_FOrdGreaterThan(const Instruction& instruction)
{
    /*
    OpFOrdGreaterThan

    Floating-point comparison if operands are ordered and Operand 1 is greater than Operand 2.
    Result Type must be a scalar or vector of Boolean type.

    The type of Operand 1 and Operand 2 must be a scalar or vector of floating-point type.
    They must have the same type, and they must have the same number of components as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpFOrdGreaterThan);

    uint32_t type_id     = instruction.words[1];
    uint32_t result_id   = instruction.words[2];
    uint32_t operand1_id = instruction.words[3];
    uint32_t operand2_id = instruction.words[4];

    Type         type    = GetTypeByTypeId(type_id);
    const Value& val_op1 = GetValue(operand1_id);
    const Value& val_op2 = GetValue(operand2_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands set to be vector type in Op_FOrdGreaterThan, but they are not, illegal "
                "input parameters");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length in Op_UGreaterThanEqual");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<double>(vec1->elems[i]) && std::holds_alternative<double>(vec2->elems[i]),
                    "Found non-floating point operand in Op_FOrdGreaterThan vector operands");

            Value elem_result = (uint64_t)(std::get<double>(vec1->elems[i]) > std::get<double>(vec2->elems[i]));
            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        Value result = (uint64_t)(std::get<double>(val_op1) > std::get<double>(val_op2));
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type in Op_FOrdGreaterThan, must be vector or float");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_FOrdGreaterThanEqual(const Instruction& instruction)
{
    /*
    OpFOrdGreaterThanEqual

    Floating-point comparison if operands are ordered and Operand 1 is greater than or equal to Operand 2.

    Result Type must be a scalar or vector of Boolean type.

    The type of Operand 1 and Operand 2 must be a scalar or vector of floating-point type.
    They must have the same type, and they must have the same number of components as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpFOrdGreaterThanEqual);

    uint32_t type_id     = instruction.words[1];
    uint32_t result_id   = instruction.words[2];
    uint32_t operand1_id = instruction.words[3];
    uint32_t operand2_id = instruction.words[4];

    Type         type    = GetTypeByTypeId(type_id);
    const Value& val_op1 = GetValue(operand1_id);
    const Value& val_op2 = GetValue(operand2_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands set to be vector type in Op_FOrdGreaterThanEqual, but they are not, illegal "
                "input parameters");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length in Op_UGreaterThanEqual");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<double>(vec1->elems[i]) && std::holds_alternative<double>(vec2->elems[i]),
                    "Found non-floating point operand in Op_FOrdGreaterThanEqual vector operands");

            Value elem_result = (uint64_t)(std::get<double>(vec1->elems[i]) >= std::get<double>(vec2->elems[i]));
            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        Value result = (uint64_t)(std::get<double>(val_op1) >= std::get<double>(val_op2));
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type in Op_FOrdGreaterThanEqual, must be vector or float");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_FOrdEqual(const Instruction& instruction)
{
    /*
    OpFOrdEqual

    Floating-point comparison for being ordered and equal.

    Result Type must be a scalar or vector of Boolean type.

    The type of Operand 1 and Operand 2 must be a scalar or vector of floating-point type.
    They must have the same type, and they must have the same number of components as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpFOrdEqual);

    uint32_t type_id     = instruction.words[1];
    uint32_t result_id   = instruction.words[2];
    uint32_t operand1_id = instruction.words[3];
    uint32_t operand2_id = instruction.words[4];

    Type         type    = GetTypeByTypeId(type_id);
    const Value& val_op1 = GetValue(operand1_id);
    const Value& val_op2 = GetValue(operand2_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands set to be vector type in Op_FOrdEqual, but they are not, illegal "
                "input parameters");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length in Op_UGreaterThanEqual");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<double>(vec1->elems[i]) && std::holds_alternative<double>(vec2->elems[i]),
                    "Found non-floating point operand in Op_FOrdEqual vector operands");

            Value elem_result = (uint64_t)(std::get<double>(vec1->elems[i]) == std::get<double>(vec2->elems[i]));
            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        Value result = (uint64_t)(std::get<double>(val_op1) == std::get<double>(val_op2));
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type in Op_FOrdEqual, must be vector or float");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_FOrdNotEqual(const Instruction& instruction)
{
    /*
    OpFOrdNotEqual

    Floating-point comparison for being ordered and not equal.

    Result Type must be a scalar or vector of Boolean type.

    The type of Operand 1 and Operand 2 must be a scalar or vector of floating-point type.
    They must have the same type, and they must have the same number of components as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpFOrdNotEqual);

    uint32_t type_id     = instruction.words[1];
    uint32_t result_id   = instruction.words[2];
    uint32_t operand1_id = instruction.words[3];
    uint32_t operand2_id = instruction.words[4];

    Type         type    = GetTypeByTypeId(type_id);
    const Value& val_op1 = GetValue(operand1_id);
    const Value& val_op2 = GetValue(operand2_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands set to be vector type in Op_FOrdNotEqual, but they are not, illegal "
                "input parameters");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length in Op_UGreaterThanEqual");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<double>(vec1->elems[i]) && std::holds_alternative<double>(vec2->elems[i]),
                    "Found non-floating point operand in Op_FOrdNotEqual vector operands");

            Value elem_result = (uint64_t)(std::get<double>(vec1->elems[i]) != std::get<double>(vec2->elems[i]));
            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        Value result = (uint64_t)(std::get<double>(val_op1) != std::get<double>(val_op2));
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type in Op_FOrdNotEqual, must be vector or float");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_FUnordNotEqual(const Instruction& instruction)
{
    /*
    OpFUnordNotEqual

    Floating-point comparison for being unordered or not equal.
    */
    assert(instruction.opcode == spv::Op::OpFUnordNotEqual);

    uint32_t type_id     = instruction.words[1];
    uint32_t result_id   = instruction.words[2];
    uint32_t operand1_id = instruction.words[3];
    uint32_t operand2_id = instruction.words[4];

    Type         type    = GetTypeByTypeId(type_id);
    const Value& val_op1 = GetValue(operand1_id);
    const Value& val_op2 = GetValue(operand2_id);

    auto compute_unord_not_equal = [](double a, double b) -> uint64_t
    {
        return (uint64_t)(std::isnan(a) || std::isnan(b) || (a != b));
    };

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands set to be vector type in Op_FUnordNotEqual, but they are not");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length in Op_FUnordNotEqual");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<double>(vec1->elems[i]) && std::holds_alternative<double>(vec2->elems[i]),
                    "Found non-floating point operand in Op_FUnordNotEqual vector operands");

            result_vec->elems.push_back(
                compute_unord_not_equal(std::get<double>(vec1->elems[i]), std::get<double>(vec2->elems[i])));
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        assertmc(std::holds_alternative<double>(val_op1) && std::holds_alternative<double>(val_op2),
                "Operands not of float type in Op_FUnordNotEqual");
        Value result = compute_unord_not_equal(std::get<double>(val_op1), std::get<double>(val_op2));
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type in Op_FUnordNotEqual, must be vector or float");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_CompositeExtract(const Instruction& instruction)
{
    /*
    OpCompositeExtract

    Extract a part of a composite object.
    Result Type must be the type of object selected by the last provided index. The instruction result is the extracted
    object. Composite is the composite to extract from.

    Indexes walk the type hierarchy, potentially down to component granularity, to select the part to extract.
    All indexes must be in bounds. All composite constituents use zero-based numbering, as described by their
    OpType…​ instruction. Each index is an unsigned 32-bit integer.
    */
    assert(instruction.opcode == spv::Op::OpCompositeExtract);

    uint32_t result_id    = instruction.words[2];
    uint32_t composite_id = instruction.words[3];

    const Value* current_composite = &(GetValue(composite_id));
    for (uint32_t i = 4; i < instruction.word_count; ++i)
    {
        uint32_t literal_index = instruction.words[i];

        if (std::holds_alternative<std::shared_ptr<AggregateV>>(*current_composite))
        {
            auto agg = std::get<std::shared_ptr<AggregateV>>(*current_composite);

            assertmc(literal_index < agg->elems.size(), "Aggregate index OOB");

            current_composite = &agg->elems[literal_index];
        }
        else if (std::holds_alternative<std::shared_ptr<VectorV>>(*current_composite))
        {
            auto vec = std::get<std::shared_ptr<VectorV>>(*current_composite);

            assertmc(literal_index < vec->elems.size(), "Vector index OOB");

            current_composite = &vec->elems[literal_index];
        }
        else if (std::holds_alternative<std::shared_ptr<MatrixV>>(*current_composite))
        {
            auto matrix = std::get<std::shared_ptr<MatrixV>>(*current_composite);

            assertmc(literal_index < matrix->cols.size(), "Matrix index OOB");

            current_composite = &matrix->cols[literal_index];
        }
        else
        {
            assertxc("Pointer dereference into non-composite object");
        }
    }

    SetValue(result_id, *current_composite);

    if (instruction.word_count >= 5)
    {
        std::vector<uint32_t> selected_path;
        selected_path.reserve(instruction.word_count - 4);
        for (uint32_t i = 4; i < instruction.word_count; ++i)
        {
            selected_path.push_back(instruction.words[i]);
        }

        const ValueMetadata& composite_meta = value_meta_[composite_id];
        TryProjectAggregateSubobjectValueRange(result_id,
                                               composite_meta.component_ranges,
                                               composite_meta.subobject_scalar_ranges,
                                               selected_path);
        ProjectAggregateSubobjectInvocationDependence(result_id, composite_meta, selected_path);
        // TODO: Support direct SSA component sources by projecting composite_meta.elementwise_relation through this
        // selected_path with TryProjectAggregateSubobjectElementwiseSource(). The projections above currently cover
        // only range and invocation dependence.
    }

    TransferFlags(result_id, instruction.words[3]);
}

void SPIRVSimulator::Op_Bitcast(const Instruction& instruction)
{
    /*
    OpBitcast

    Bit pattern-preserving type conversion.

    Result Type must be an OpTypePointer, or a scalar or vector of numerical-type.

    Operand must have a type of OpTypePointer, or a scalar or vector of numerical-type.
    It must be a different type than Result Type.

    Before version 1.5: If either Result Type or Operand is a pointer, the other must be a pointer or an integer scalar.
    Starting with version 1.5: If either Result Type or Operand is a pointer, the other must be a pointer,
    an integer scalar, or an integer vector.

    If both Result Type and the type of Operand are pointers, they both must point into same storage class.

    Behavior is undefined if the storage class of Result Type does not match the one used by the operation that
    produced the value of Operand.

    If Result Type has the same number of components as Operand, they must also have the same component width,
    and results are computed per component.

    If Result Type has a different number of components than Operand, the total number of bits in Result Type must
    equal the total number of
    bits in Operand.

    Let L be the type, either Result Type or Operand’s type, that has the larger number of components. Let S be the
    other type, with the smaller number of components. The number of components in L must be an integer multiple of the
    number of components in S. The first component (that is, the only or lowest-numbered component) of S maps to the
    first components of L, and so on, up to the last component of S mapping to the last components of L. Within this
    mapping, any single component of S (mapping to multiple components of L) maps its lower-ordered bits to the
    lower-numbered components of L.
    */
    assert(instruction.opcode == spv::Op::OpBitcast);

    uint32_t type_id    = instruction.words[1];
    uint32_t result_id  = instruction.words[2];
    uint32_t operand_id = instruction.words[3];

    const Value& operand      = GetValue(operand_id);
    Type         operand_type = GetTypeByResultId(operand_id);

    const Type& type = GetTypeByTypeId(type_id);

    //
    // First, we extract all the data from the operands into a vector
    //
    std::vector<std::byte> bytes;
    if (std::holds_alternative<std::shared_ptr<MatrixV>>(operand))
    {
        assertmc(type.kind == Type::Kind::CooperativeMatrixKHR &&
                operand_type.kind == Type::Kind::CooperativeMatrixKHR,
                "can only bitcast coopMatrices to other coopMatrices");
        //verify result.size == operand.size
        assertmc(std::get<uint64_t>(GetValue(type.coopMatrix.col_count_id)) ==
                std::get<uint64_t>(GetValue(operand_type.coopMatrix.col_count_id)),
                "Result operand, size mismatch - columns");
        assertmc(std::get<uint64_t>(GetValue(type.coopMatrix.row_count_id)) ==
                std::get<uint64_t>(GetValue(operand_type.coopMatrix.row_count_id)),
                "Result operand, size mismatch - rows");

        const Type&              elem_type = GetTypeByTypeId(operand_type.coopMatrix.component_type_id);
        std::shared_ptr<MatrixV> matrix    = std::get<std::shared_ptr<MatrixV>>(operand);
        for ( const Value& col : matrix->cols)
        {
            std::shared_ptr<VectorV> column = std::get<std::shared_ptr<VectorV>>(col);
            for (const Value& elem : column->elems)
            {
                if (std::holds_alternative<double>(elem))
                {
                    double value = std::get<double>(elem);
                    extract_bytes<double>(bytes, value, elem_type.scalar.width);
                }
                else if (std::holds_alternative<uint64_t>(elem))
                {
                    uint64_t value = std::get<uint64_t>(elem);
                    extract_bytes<uint64_t>(bytes, value, elem_type.scalar.width);
                }
                else if (std::holds_alternative<int64_t>(elem))
                {
                    int64_t value = std::get<int64_t>(elem);
                    extract_bytes<int64_t>(bytes, value, elem_type.scalar.width);
                }
                else
                {
                    assertxc("invalid operand element type in Op_Bitcast, must be numeric");
                }
            }
        }
    }
    else if (std::holds_alternative<std::shared_ptr<VectorV>>(operand))
    {
        const Type&              elem_type = GetTypeByTypeId(operand_type.vector.elem_type_id);
        std::shared_ptr<VectorV> vec       = std::get<std::shared_ptr<VectorV>>(operand);
        for (const Value& element : vec->elems)
        {
            if (std::holds_alternative<double>(element))
            {
                double value = std::get<double>(element);
                extract_bytes<double>(bytes, value, elem_type.scalar.width);
            }
            else if (std::holds_alternative<uint64_t>(element))
            {
                uint64_t value = std::get<uint64_t>(element);
                extract_bytes<uint64_t>(bytes, value, elem_type.scalar.width);
            }
            else if (std::holds_alternative<int64_t>(element))
            {
                int64_t value = std::get<int64_t>(element);
                extract_bytes<int64_t>(bytes, value, elem_type.scalar.width);
            }
            else
            {
                assertxc("invalid operand element type in Op_Bitcast, must be numeric");
            }
        }
    }
    else if (std::holds_alternative<double>(operand))
    {
        double value = std::get<double>(operand);
        extract_bytes<double>(bytes, value, operand_type.scalar.width);
    }
    else if (std::holds_alternative<uint64_t>(operand))
    {
        uint64_t value = std::get<uint64_t>(operand);
        extract_bytes<uint64_t>(bytes, value, operand_type.scalar.width);
    }
    else if (std::holds_alternative<int64_t>(operand))
    {
        int64_t value = std::get<int64_t>(operand);
        extract_bytes<int64_t>(bytes, value, operand_type.scalar.width);
    }
    else if (std::holds_alternative<PointerV>(operand))
    {
        // Take the easy out if its just pointer to pointer conversion
        if (type.kind == Type::Kind::Pointer)
        {
            SetValue(result_id, operand);
            TransferFlags(result_id, operand_id);
            PropagateBitcastInvocationDependence(result_id, operand_id, type, operand_type);

            // TODO: Compare pointer with candidates here and track

            return;
        }
        // We currently dont handle this, we could do it by storing the pointer in a
        // special container and storing a index into that container in the result here
        assertxc("Pointer to non-pointer Op_Bitcast detected, must add support for this!");
    }
    else
    {
        assertxc("invalid operand type in Op_Bitcast, must be vector or numeric");
    }

    //
    // Then we map this memory to the result value
    //
    bool holds_pbuffer_ptr = false;
    Value result;
    if (type.kind == Type::Kind::CooperativeMatrixKHR)
    {
        const Type&              elem_type       = GetTypeByTypeId(type.coopMatrix.component_type_id);
        uint32_t                 elem_size_bytes = elem_type.scalar.width / 8;
        std::shared_ptr<MatrixV> mat             = std::make_shared<MatrixV>();
        uint32_t                 current_byte    = 0;
        uint64_t col_count = std::get<uint64_t>(GetValue(operand_type.coopMatrix.col_count_id));
        uint64_t row_count = std::get<uint64_t>(GetValue(operand_type.coopMatrix.row_count_id));

        for (uint64_t col = 0; col < col_count; ++col)
        {
            std::shared_ptr<VectorV> column = std::make_shared<VectorV>();
            for (uint64_t row = 0; row < row_count; ++row)
            {

                if (elem_type.kind == Type::Kind::Float)
                {
                    double value = 0.0;
                    std::memcpy(&value, &(bytes[current_byte]), elem_size_bytes);
                    column->elems.push_back(value);
                }
                else if ((elem_type.kind == Type::Kind::Int) && !elem_type.scalar.is_signed)
                {
                    uint64_t value = 0;
                    std::memcpy(&value, &(bytes[current_byte]), elem_size_bytes);
                    column->elems.push_back(value);
                }
                else if ((elem_type.kind == Type::Kind::Int) && elem_type.scalar.is_signed)
                {
                    int64_t value = 0;
                    std::memcpy(&value, &(bytes[current_byte]), elem_size_bytes);
                    column->elems.push_back(value);
                }
                else
                {
                    assertxc("invalid result element type in Op_Bitcast, must be numeric");
                }
            }

            mat->cols.push_back(column);
        }

        result = mat;
    }
    else if (type.kind == Type::Kind::Vector)
    {
        const Type&              elem_type       = GetTypeByTypeId(type.vector.elem_type_id);
        uint32_t                 elem_size_bytes = elem_type.scalar.width / 8;
        std::shared_ptr<VectorV> vec             = std::make_shared<VectorV>();
        uint32_t                 current_byte    = 0;

        for (unsigned i = 0; i < type.vector.elem_count; ++i)
        {
            if (elem_type.kind == Type::Kind::Float)
            {
                double value = 0.0;
                std::memcpy(&value, &(bytes[current_byte]), elem_size_bytes);
                vec->elems.push_back(value);
            }
            else if ((elem_type.kind == Type::Kind::Int) && !elem_type.scalar.is_signed)
            {
                uint64_t value = 0;
                std::memcpy(&value, &(bytes[current_byte]), elem_size_bytes);
                vec->elems.push_back(value);
            }
            else if ((elem_type.kind == Type::Kind::Int) && elem_type.scalar.is_signed)
            {
                int64_t value = 0;
                std::memcpy(&value, &(bytes[current_byte]), elem_size_bytes);
                vec->elems.push_back(value);
            }
            else
            {
                assertxc("invalid result element type in Op_Bitcast, must be numeric");
            }

            current_byte += elem_size_bytes;
        }

        result = vec;
    }
    else if (type.kind == Type::Kind::Float)
    {
        double value = 0.0;
        std::memcpy(&value, bytes.data(), type.scalar.width / 8);

        result = value;
    }
    else if ((type.kind == Type::Kind::Int) && !type.scalar.is_signed)
    {
        uint64_t value = 0;
        if (operand_type.scalar.width < 64){
                uint16_t offset = 8 - bytes.size();
                assertm(offset > 0, "Error when using Op_Bitcast");
                std::memcpy(reinterpret_cast<std::byte*>(&value), bytes.data(), bytes.size());
        }
        else
        {
                std::memcpy(&value, bytes.data(), type.scalar.width / 8);
        }

        result = value;
    }
    else if ((type.kind == Type::Kind::Int) && type.scalar.is_signed)
    {
        int64_t value = 0;
        // the width of the type is being expanded
        if (operand_type.scalar.width < 64){
                uint64_t tmp = 0;
                uint16_t offset = 8 - bytes.size();
                assertm(offset > 0, "Error when using Op_Bitcast");
                std::memcpy(reinterpret_cast<std::byte*>(&tmp), bytes.data(), bytes.size());
                value = SignExtendToInt64(tmp, operand_type.scalar.width);
        }
        else
        {
                std::memcpy(reinterpret_cast<std::byte*>(&value), bytes.data(), type.scalar.width / 8);
        }

        result = value;
    }
    else if (type.kind == Type::Kind::Pointer)
    {
        // This is one of the main cases we want to detect, a non-pointer type is cast to a pointer
        // If the storage class is PhysicalStorageBuffer we map it to an external address handle
        // In turn, this can be used in combination with inputs to read from the pbuffer

        // This is unhandled (and probably illegal?)
        assertmc(type.pointer.storage_class == spv::StorageClass::StorageClassPhysicalStorageBuffer,
                "Attempt to Op_Bitcast to a non PhysicalStorageBuffer storage class object");

        uint64_t pointer_value = 0;
        std::memcpy(&pointer_value, bytes.data(), sizeof(uint64_t));

        const std::byte* remapped_pointer = RemapPhysicalToHostPointer(pointer_value);

        PointerV new_pointer{
            bit_cast<uint64_t>(remapped_pointer), 0, type_id, result_id, type.pointer.storage_class, {}
        };
        physical_address_pointers_.push_back(new_pointer);
        result = new_pointer;

        // Here we need to find the source of the values that eventually became the pointer above
        // so that any tool using the simulator can extract and deal with them.
        PhysicalAddressData pointer_data;
        pointer_data.bit_components    = FindDataSourcesFromResultID(operand_id);
        pointer_data.raw_pointer_value = pointer_value;
        simulation_results_->physical_address_data.push_back(std::move(pointer_data));
        HandleElementwisePhysicalAddressResult(operand_id, sizeof(uint64_t));
        holds_pbuffer_ptr = true;
    }
    else
    {
        assertxc("invalid result type in Op_Bitcast, must be vector, pointer or numeric");
    }

    SetValue(result_id, result);

    TransferFlags(result_id, operand_id);
    PropagateBitcastInvocationDependence(result_id, operand_id, type, operand_type);
    if (holds_pbuffer_ptr)
    {
        SetHoldsPbufferPtr(result_id);
        SetHoldsPbufferPtr(operand_id);
    }
}

void SPIRVSimulator::Op_IMul(const Instruction& instruction)
{
    /*
    OpIMul

    Integer multiplication of Operand 1 and Operand 2.
    Result Type must be a scalar, vector of integer type or CooperativeMatrix.

    The type of Operand 1 and Operand 2 must be a scalar or vector of integer type.
    They must have the same number of components as Result Type. They must have the same component width as Result Type.

    The resulting value equals the low-order N bits of the correct result R, where N is the component width and R is
    computed with enough precision to avoid overflow and underflow.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpIMul);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];

    const Type& type = GetTypeByTypeId(type_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        const Value& val_op1 = GetValue(instruction.words[3]);
        const Value& val_op2 = GetValue(instruction.words[4]);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands not of vector type in Op_IMul");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands not of equal/correct length in Op_IMul");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            Value elem_result;

            if (std::holds_alternative<uint64_t>(vec1->elems[i]) && std::holds_alternative<uint64_t>(vec2->elems[i]))
            {
                elem_result = (std::get<uint64_t>(vec1->elems[i]) * std::get<uint64_t>(vec2->elems[i]));
            }
            else if (std::holds_alternative<int64_t>(vec1->elems[i]) && std::holds_alternative<int64_t>(vec2->elems[i]))
            {
                elem_result = (std::get<int64_t>(vec1->elems[i]) * std::get<int64_t>(vec2->elems[i]));
            }
            else
            {
                assertx("Could not find valid parameter type combination for Op_IMul vector operand");
            }

            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Int)
    {
        Value        result;
        const Value& op1 = GetValue(instruction.words[3]);
        const Value& op2 = GetValue(instruction.words[4]);

        if (std::holds_alternative<uint64_t>(op1) && std::holds_alternative<uint64_t>(op2))
        {
            result = (std::get<uint64_t>(op1) * std::get<uint64_t>(op2));
        }
        else if (std::holds_alternative<int64_t>(op1) && std::holds_alternative<int64_t>(op2))
        {
            result = (std::get<int64_t>(op1) * std::get<int64_t>(op2));
        }
        else
        {
            assertx("Could not find valid parameter type combination for Op_IMul");
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::CooperativeMatrixKHR)
    {
        uint32_t op1_id = instruction.words[3];
        uint32_t op2_id = instruction.words[4];

        const Type& op1_type = GetTypeByResultId(op1_id);
        const Type& op2_type = GetTypeByResultId(op2_id);
        const Type& result_type = GetTypeByResultId(result_id);

        assertmc(op1_type.kind == Type::Kind::CooperativeMatrixKHR,
                "Op1 must be Cooperative Matrix");
        assertmc(op2_type.kind == Type::Kind::CooperativeMatrixKHR,
                "Op2 must be Cooperative Matrix");
        assertmc(GetTypeByTypeId(op1_type.coopMatrix.component_type_id).kind ==
                GetTypeByTypeId(op2_type.coopMatrix.component_type_id).kind,
                "matrix component type must be same for both operand");

        const Value& op1_val = GetValue(op1_id);
        const Value& op2_val = GetValue(op2_id);

        assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(op1_val),
                "what? op1 is coopMatrix, but does not contain MatrixV");
        assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(op2_val),
                "what? op2 is coopMatrix, but does not contain MatrixV");
        std::shared_ptr<MatrixV> op1_matrix = std::get<std::shared_ptr<MatrixV>>(op1_val);
        std::shared_ptr<MatrixV> op2_matrix = std::get<std::shared_ptr<MatrixV>>(op2_val);
        auto bin_op_mul = [](const Value& lhs, const Value& rhs) -> Value{
            if (std::holds_alternative<uint64_t>(lhs) && std::holds_alternative<uint64_t>(rhs))
            {
                return (std::get<uint64_t>(lhs) * std::get<uint64_t>(rhs));
            }
            else if (std::holds_alternative<int64_t>(lhs) && std::holds_alternative<int64_t>(rhs))
            {
                return (std::get<int64_t>(lhs) * std::get<int64_t>(rhs));
            }

            assertx("Could not find valid parameter type combination for Op_IMul");
        };
        std::shared_ptr<MatrixV> result = MatrixElementWiseOp(op1_matrix, op2_matrix, bin_op_mul);
        assertmc(result != nullptr, "OpIMul: matrices not the same size");
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type for Op_IMul, must be vector or integer type");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
    PropagateBinaryRangeMul(result_id, instruction.words[3], instruction.words[4]);
    PropagateElementwiseBinaryInvocationDependence(result_id, instruction.words[3], instruction.words[4]);
}

void SPIRVSimulator::Op_ConvertUToPtr(const Instruction& instruction)
{
    /*
    OpConvertUToPtr

    Bit pattern-preserving conversion of an unsigned scalar integer to a pointer.

    Result Type must be a physical pointer type.

    Integer Value must be a scalar of integer type, whose Signedness operand is 0. If the bit width of
    Integer Value is smaller than that of Result Type, the conversion zero extends Integer Value.
    If the bit width of Integer Value is larger than that of Result Type, the conversion truncates Integer Value.
    For same-width Integer Value and Result Type, this is the same as OpBitcast.

    Behavior is undefined if the storage class of Result Type does not match the one used by the operation
    that produced the value of Integer Value.
    */
    assert(instruction.opcode == spv::Op::OpConvertUToPtr);

    uint32_t type_id    = instruction.words[1];
    uint32_t result_id  = instruction.words[2];
    uint32_t integer_id = instruction.words[3];

    Type         type    = GetTypeByTypeId(type_id);
    const Value& operand = GetValue(integer_id);

    // This is unhandled (and probably illegal?)
    assertmc(type.pointer.storage_class == spv::StorageClass::StorageClassPhysicalStorageBuffer,
            "Attempt to Op_ConvertUToPtr to a non PhysicalStorageBuffer storage class object");

    uint64_t pointer_value = std::get<uint64_t>(operand);

    const std::byte* remapped_pointer = RemapPhysicalToHostPointer(pointer_value);

    PointerV new_pointer{ bit_cast<uint64_t>(remapped_pointer), 0, type_id, result_id, type.pointer.storage_class, {} };
    // TODO: Derive IDX path from buffer_offset_bytes, assume whole array is packed with same type as pointee type
    physical_address_pointers_.push_back(new_pointer);
    SetValue(result_id, new_pointer);

    // Here we need to find the source of the values that eventually became the pointer above
    // so that any tool using the simulator can extract and deal with them.
    PhysicalAddressData pointer_data;
    pointer_data.bit_components    = FindDataSourcesFromResultID(integer_id);
    pointer_data.raw_pointer_value = pointer_value;
    simulation_results_->physical_address_data.push_back(std::move(pointer_data));
    HandleElementwisePhysicalAddressResult(integer_id, sizeof(uint64_t));

    TransferFlags(result_id, integer_id);
    CopyInvocationDependenceMetadata(result_id, integer_id);
    SetHoldsPbufferPtr(result_id);
    if (GetIntegerWidthByResultId(integer_id) == 64)
    {
        SetHoldsPbufferPtr(integer_id);
    }
}

void SPIRVSimulator::Op_UDiv(const Instruction& instruction)
{
    /*
    OpUDiv

    Unsigned-integer division of Operand 1 divided by Operand 2.
    Result Type must be a scalar or vector of integer type, whose Signedness operand is 0.
    The types of Operand 1 and Operand 2 both must be the same as Result Type.

    Results are computed per component. Behavior is undefined if Operand 2 is 0.
    */
    assert(instruction.opcode == spv::Op::OpUDiv);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];

    Type         type    = GetTypeByTypeId(type_id);
    const Value& val_op1 = GetValue(instruction.words[3]);
    const Value& val_op2 = GetValue(instruction.words[4]);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands set to be vector type, but they are not, illegal input parameters");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            Value elem_result;

            // TODO: Operands dont have to be unsigned, deal with it and remove the asserts
            assertmc(std::holds_alternative<uint64_t>(vec1->elems[i]) &&
                        std::holds_alternative<uint64_t>(vec2->elems[i]),
                    "Found non-unsigned int operand vector operands");

            uint64_t op2 = std::get<uint64_t>(vec2->elems[i]);
            if (op2 == 0)
            {
                if (verbose_)
                {
                    std::cout << "Divisor in OpUDiv is 0, this is undefined behaviour, setting to 1"
                              << std::endl;
                }

                op2 = 1;
            }

            elem_result = std::get<uint64_t>(vec1->elems[i]) / op2;

            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Int)
    {
        // TODO: Operands dont have to be unsigned, deal with it and remove the asserts
        assertmc(std::holds_alternative<uint64_t>(val_op1) && std::holds_alternative<uint64_t>(val_op2),
                "Found non-unsigned int operand");

        uint64_t op2 = std::get<uint64_t>(val_op2);
        if (op2 == 0)
        {
            if (verbose_)
            {
                std::cout << "Divisor in OpUDiv is 0, this is undefined behaviour, setting to 1"
                          << std::endl;
            }

            op2 = 1;
        }

        Value result = std::get<uint64_t>(val_op1) / op2;

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::CooperativeMatrixKHR)
    {
        uint32_t op1_id = instruction.words[3];
        uint32_t op2_id = instruction.words[4];

        const Type& op1_type = GetTypeByResultId(op1_id);
        const Type& op2_type = GetTypeByResultId(op2_id);
        const Type& result_type = GetTypeByResultId(result_id);

        assertmc(op1_type.kind == Type::Kind::CooperativeMatrixKHR,
                "Op1 must be Cooperative Matrix");
        assertmc(op2_type.kind == Type::Kind::CooperativeMatrixKHR,
                "Op2 must be Cooperative Matrix");
        assertmc(GetTypeByTypeId(op1_type.coopMatrix.component_type_id).kind ==
                GetTypeByTypeId(op2_type.coopMatrix.component_type_id).kind,
                "matrix component type must be same for both operands");
        assertmc(!GetTypeByTypeId(op2_type.coopMatrix.component_type_id).scalar.is_signed,
                "OpUDiv: Divisor must be unsigned");

        const Value& op1_val = GetValue(op1_id);
        const Value& op2_val = GetValue(op2_id);

        assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(op1_val),
                "what? op1 is coopMatrix, but does not contain MatrixV");
        assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(op2_val),
                "what? op2 is coopMatrix, but does not contain MatrixV");
        std::shared_ptr<MatrixV> op1_matrix = std::get<std::shared_ptr<MatrixV>>(op1_val);
        std::shared_ptr<MatrixV> op2_matrix = std::get<std::shared_ptr<MatrixV>>(op2_val);
        auto bin_op_div = [](const Value& lhs, const Value& rhs) -> Value{
            if (std::holds_alternative<uint64_t>(lhs) && std::holds_alternative<uint64_t>(rhs))
            {
                uint64_t rh = std::get<uint64_t>(rhs);
                if (rh == 0){
                    rh = 1;
                }
                return (std::get<uint64_t>(lhs) / rh);
            }
            else if (std::holds_alternative<int64_t>(lhs) && std::holds_alternative<uint64_t>(rhs))
            {
                uint64_t rh = std::get<uint64_t>(rhs);
                if (rh == 0){
                    rh = 1;
                }
                return (std::get<int64_t>(lhs) / rh);
            }
            else if (std::holds_alternative<uint64_t>(lhs) && std::holds_alternative<int64_t>(rhs))
            {
                int64_t rh = std::get<int64_t>(rhs);
                if (rh == 0){
                    rh = 1;
                }
                return (std::get<uint64_t>(lhs) / rh);
            }
            else if (std::holds_alternative<int64_t>(lhs) && std::holds_alternative<int64_t>(rhs))
            {
                int64_t rh = std::get<int64_t>(rhs);
                if (rh == 0){
                    rh = 1;
                }
                return (std::get<int64_t>(lhs) / rh);
            }
            else
            {
                assertx("Could not find valid parameter type combination for Op_UDiv");
            }
        };
        std::shared_ptr<MatrixV> result = MatrixElementWiseOp(op1_matrix, op2_matrix, bin_op_div);
        assertmc(result != nullptr, "OpIMul: matrices not the same size");
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or unsigned-integer");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
    PropagateBinaryRangeDiv(result_id, instruction.words[3], instruction.words[4]);
    PropagateElementwiseUnsignedDivModInvocationDependence(result_id, instruction.words[3], instruction.words[4]);
}

void SPIRVSimulator::Op_UMod(const Instruction& instruction)
{
    /*
    OpUMod

    Unsigned modulo operation of Operand 1 modulo Operand 2.
    Result Type must be a scalar or vector of integer type, whose Signedness operand is 0.
    The types of Operand 1 and Operand 2 both must be the same as Result Type.

    Results are computed per component. Behavior is undefined if Operand 2 is 0.
    */
    assert(instruction.opcode == spv::Op::OpUMod);

    uint32_t type_id     = instruction.words[1];
    uint32_t result_id   = instruction.words[2];
    uint32_t operand1_id = instruction.words[3];
    uint32_t operand2_id = instruction.words[4];

    const Type& type = GetTypeByTypeId(type_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        const Value& val_op1 = GetValue(operand1_id);
        const Value& val_op2 = GetValue(operand2_id);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands set to be vector type, but they are not, illegal input parameters");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            Value elem_result;

            assertmc(std::holds_alternative<uint64_t>(vec1->elems[i]) &&
                        std::holds_alternative<uint64_t>(vec2->elems[i]),
                    "Found non-unsigned int operand in vector operands");

            uint64_t op2_val = std::get<uint64_t>(vec2->elems[i]);

            if (op2_val == 0)
            {
                op2_val = 1;

                if (!ValueIsArbitrary(operand2_id))
                {
                    std::cout
                        << "WARNING: Second operand is 0 in Op_UMod, shader has undefined behaviour"
                        << std::endl;
                }
            }

            elem_result = std::get<uint64_t>(vec1->elems[i]) % op2_val;

            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Int)
    {
        const Value& op1 = GetValue(operand1_id);
        const Value& op2 = GetValue(operand2_id);

        Value result;
        assertmc(std::holds_alternative<uint64_t>(op1) && std::holds_alternative<uint64_t>(op2),
                "Found non-unsigned int operand");

        uint64_t op2_val = std::get<uint64_t>(op2);

        if (op2_val == 0)
        {
            op2_val = 1;

            if (!ValueIsArbitrary(operand2_id))
            {
                std::cout << "WARNING: Second operand is 0 in Op_UMod, shader has undefined behaviour"
                          << std::endl;
            }
        }

        result = std::get<uint64_t>(op1) % op2_val;

        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or unsigned-integer");
    }

    TransferFlags(result_id, operand1_id);
    TransferFlags(result_id, operand2_id);
    PropagateBinaryRangeMod(result_id, operand1_id, operand2_id);
    PropagateElementwiseUnsignedDivModInvocationDependence(result_id, operand1_id, operand2_id);
}

void SPIRVSimulator::Op_SRem(const Instruction& instruction)
{
    /*
    OpSRem

    Signed remainder operation for the remainder whose sign matches the sign of Operand 1.

    Result Type must be a scalar or vector of integer type.

    The type of Operand 1 and Operand 2 must be a scalar or vector of integer type.
    They must have the same number of components as Result Type.
    They must have the same component width as Result Type.

    Results are computed per component. Behavior is undefined if Operand 2 is 0.
    Behavior is undefined if Operand 2 is -1 and Operand 1 is the minimum representable value for the operands' type, causing signed overflow.
    Otherwise, the result is the remainder r of Operand 1 divided by Operand 2 where if r != 0, the sign of r is the same as the sign of Operand 1.
    */
    assert(instruction.opcode == spv::Op::OpSRem);

    uint32_t type_id     = instruction.words[1];
    uint32_t result_id   = instruction.words[2];
    uint32_t operand1_id = instruction.words[3];
    uint32_t operand2_id = instruction.words[4];

    const Value& operand_1 = GetValue(operand1_id);
    const Value& operand_2 = GetValue(operand2_id);
    const Type&  type      = GetTypeByTypeId(type_id);

    if (type.kind == Type::Kind::Vector)
    {
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand_1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(operand_2),
                "Operands set to be vector type, but they are not, illegal input parameters");

        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        auto vec1 = std::get<std::shared_ptr<VectorV>>(operand_1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(operand_2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<int64_t>(vec1->elems[i]) &&
                        std::holds_alternative<int64_t>(vec2->elems[i]),
                    "Found non-signed int operand in vector operands for Op_SRem");

            int64_t val_1 = std::get<int64_t>(vec1->elems[i]);
            int64_t val_2 = std::get<int64_t>(vec2->elems[i]);

            if (val_2 == 0)
            {
                val_2 = 1;
                if (!ValueIsArbitrary(operand2_id))
                {
                    std::cout << "WARNING: Second operand is 0 in Op_SRem, shader has undefined behaviour"
                              << std::endl;
                }
            }
            if (val_2 == -1 && val_1 == INT64_MIN)
            {
                std::cout << "WARNING: elem value of second operand is -1 and that of first operand is minimum in Op_SRem. Causing signed overflow."
                          << std::endl;
            }

            int64_t elem_result = val_1 % val_2;
            result_vec->elems.push_back(elem_result);
        }
        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Int)
    {
        assertmc(std::holds_alternative<int64_t>(operand_1) && std::holds_alternative<int64_t>(operand_2),
                "Found non-signed int operand in Op_SRem");

        int64_t val_1 = std::get<int64_t>(operand_1);
        int64_t val_2 = std::get<int64_t>(operand_2);

        if (val_2 == 0)
        {
            val_2 = 1;
            if (!ValueIsArbitrary(operand2_id))
            {
                std::cout << "WARNING: Second operand is 0 in Op_SRem, shader has undefined behaviour"
                          << std::endl;
            }
        }
        if (val_2 == -1 && val_1 == INT64_MIN)
        {
            std::cout << "WARNING: Second operand is -1 and first operand is minimum in Op_SRem. Causing signed overflow."
                      << std::endl;
        }

        int64_t result = val_1 % val_2;
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or signed-integer");
    }

    TransferFlags(result_id, operand1_id);
    TransferFlags(result_id, operand2_id);
}

void SPIRVSimulator::Op_SMod(const Instruction& instruction)
{
    /*
    OpSMod

    Signed remainder operation for the remainder whose sign matches the sign of Operand 2.

    Result Type must be a scalar or vector of integer type.

    The type of Operand 1 and Operand 2 must be a scalar or vector of integer type.
    They must have the same number of components as Result Type.
    They must have the same component width as Result Type.

    Results are computed per component. Behavior is undefined if Operand 2 is 0.
    Behavior is undefined if Operand 2 is -1 and Operand 1 is the minimum representable value for the operands' type, causing signed overflow.
    Otherwise, the result is the remainder r of Operand 1 divided by Operand 2 where if r != 0, the sign of r is the same as the sign of Operand 2.
    */
    assert(instruction.opcode == spv::Op::OpSMod);

    uint32_t type_id     = instruction.words[1];
    uint32_t result_id   = instruction.words[2];
    uint32_t operand1_id = instruction.words[3];
    uint32_t operand2_id = instruction.words[4];

    const Value& operand_1 = GetValue(operand1_id);
    const Value& operand_2 = GetValue(operand2_id);
    const Type&  type      = GetTypeByTypeId(type_id);

    if (type.kind == Type::Kind::Vector)
    {
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand_1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(operand_2),
                "Operands set to be vector type, but they are not, illegal input parameters");

        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        auto vec1 = std::get<std::shared_ptr<VectorV>>(operand_1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(operand_2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<int64_t>(vec1->elems[i]) &&
                        std::holds_alternative<int64_t>(vec2->elems[i]),
                    "Found non-signed int operand in vector operands for Op_SMod");

            int64_t val_1 = std::get<int64_t>(vec1->elems[i]);
            int64_t val_2 = std::get<int64_t>(vec2->elems[i]);

            if (val_2 == 0)
            {
                val_2 = 1;
                if (!ValueIsArbitrary(operand2_id))
                {
                    std::cout
                        << "WARNING: Second operand is 0 in Op_SMod, shader has undefined behaviour"
                        << std::endl;
                }
            }
            if (val_2 == -1 && val_1 == INT64_MIN)
            {
                std::cout << "WARNING: elem value of second operand is -1 and that of first operand is minimum in Op_SMod. Causing signed overflow."
                          << std::endl;
            }

            int64_t elem_result = val_1 % val_2;
            if (elem_result != 0 && std::signbit(elem_result != std::signbit(val_2)))
            {
                elem_result += val_2;
            }
            result_vec->elems.push_back(elem_result);
        }
        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Int)
    {
        assertmc(std::holds_alternative<int64_t>(operand_1) && std::holds_alternative<int64_t>(operand_2),
                "Found non-signed int operand in Op_SMod");

        int64_t val_1 = std::get<int64_t>(operand_1);
        int64_t val_2 = std::get<int64_t>(operand_2);

        if (val_2 == 0)
        {
            val_2 = 1;
            if (!ValueIsArbitrary(operand2_id))
            {
                std::cout << "WARNING: Second operand is 0 in Op_SMod, shader has undefined behaviour"
                          << std::endl;
            }
        }
        if (val_2 == -1 && val_1 == INT64_MIN)
        {
            std::cout << "WARNING: Second operand is -1 and first operand is minimum in Op_SMod. Causing signed overflow."
                      << std::endl;
        }

        int64_t result = val_1 % val_2;
        if (result != 0 && std::signbit(result) != std::signbit(val_2))
        {
            result += val_2;
        }
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or signed-integer");
    }

    TransferFlags(result_id, operand1_id);
    TransferFlags(result_id, operand2_id);
}

void SPIRVSimulator::Op_ULessThan(const Instruction& instruction)
{
    /*
    OpULessThan

    Unsigned-integer comparison if Operand 1 is less than Operand 2.
    Result Type must be a scalar or vector of Boolean type.
    The type of Operand 1 and Operand 2 must be a scalar or vector of integer type. They must have the same component
    width, and they must have the same number of components as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpULessThan);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];

    const Type& type = GetTypeByTypeId(type_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        const Value& val_op1 = GetValue(instruction.words[3]);
        const Value& val_op2 = GetValue(instruction.words[4]);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands set to be vector type, but they are not, illegal input parameters");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            Value elem_result;

            assertmc(std::holds_alternative<uint64_t>(vec1->elems[i]) &&
                        std::holds_alternative<uint64_t>(vec2->elems[i]),
                    "Found non-unsigned integer operand in vector operands");

            elem_result = (uint64_t)(std::get<uint64_t>(vec1->elems[i]) < std::get<uint64_t>(vec2->elems[i]));

            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        const Value& op1 = GetValue(instruction.words[3]);
        const Value& op2 = GetValue(instruction.words[4]);

        Value result;
        assertmc(std::holds_alternative<uint64_t>(op1) && std::holds_alternative<uint64_t>(op2),
                "Found non-unsigned integer operand");

        result = (uint64_t)(std::get<uint64_t>(op1) < std::get<uint64_t>(op2));

        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or bool");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_ConstantTrue(const Instruction& instruction)
{
    /*
    OpConstantTrue
    Declare a true Boolean-type scalar constant.
    Result Type must be the scalar Boolean type.
    */
    assert(instruction.opcode == spv::Op::OpConstantTrue);

    uint32_t    type_id   = instruction.words[1];
    uint32_t    result_id = instruction.words[2];
    const Type& type      = GetTypeByTypeId(type_id);

    assertmc(type.kind == Type::Kind::BoolT, "Constant type must be bool");

    Value result = (uint64_t)1;
    SetValue(result_id, result);
    SetConstantInvocationDependence(result_id);
}

void SPIRVSimulator::Op_ConstantFalse(const Instruction& instruction)
{
    /*
    OpConstantFalse
    Declare a false Boolean-type scalar constant.
    Result Type must be the scalar Boolean type.
    */
    assert(instruction.opcode == spv::Op::OpConstantFalse);

    uint32_t    type_id   = instruction.words[1];
    uint32_t    result_id = instruction.words[2];
    const Type& type      = GetTypeByTypeId(type_id);

    assertmc(type.kind == Type::Kind::BoolT, "Constant type must be bool");

    Value result = (uint64_t)0;
    SetValue(result_id, result);
    SetConstantInvocationDependence(result_id);
}

void SPIRVSimulator::Op_ConstantNull(const Instruction& instruction)
{
    /*
    OpConstantNull

    Declare a new null constant value.

    The null value is type dependent, defined as follows:
    - Scalar Boolean: false
    - Scalar integer: 0
    - Scalar floating point: +0.0 (all bits 0)
    - All other scalars: Abstract
    - Composites: Members are set recursively to the null constant according to the null value of their constituent
    types.

    Result Type must be one of the following types:
    - Scalar or vector Boolean type
    - Scalar or vector integer type
    - Scalar or vector floating-point type
    - Pointer type
    - Event type
    - Device side event type
    - Reservation id type
    - Queue type
    - Composite type
    */
    assert(instruction.opcode == spv::Op::OpConstantNull);

    uint32_t    type_id   = instruction.words[1];
    uint32_t    result_id = instruction.words[2];
    const Type& type      = GetTypeByTypeId(type_id);


    SetValue(result_id, MakeNullValue(result_id, type_id));
    if (type.kind == Type::Kind::BoolT ||
        type.kind == Type::Kind::Int ||
        type.kind == Type::Kind::Float)
    {
        SetConstantInvocationDependence(result_id);
    }
    else if (type.kind == Type::Kind::Vector)
    {
        ValueMetadata& result_meta = value_meta_[result_id];
        result_meta.component_invocation_dependence.assign(type.vector.elem_count, InvocationDependence::Invariant);
        result_meta.invocation_dependence = SummarizeInvocationDependence(result_meta.component_invocation_dependence);
    }
    else if (type.kind == Type::Kind::Matrix)
    {
        const Type& column_type = GetTypeByTypeId(type.matrix.col_type_id);

        std::vector<InvocationDependence> component_dependence(type.matrix.col_count, InvocationDependence::Invariant);

        std::vector<SubobjectInvocationDependenceEntry> subobject_dependence;
        for (uint32_t column = 0; column < type.matrix.col_count; ++column)
        {
            for (uint32_t row = 0; row < column_type.vector.elem_count; ++row)
            {
                subobject_dependence.push_back(SubobjectInvocationDependenceEntry{
                    { column, row }, InvocationDependence::Invariant });
            }
        }

        ValueMetadata& result_meta = value_meta_[result_id];
        result_meta.component_invocation_dependence = std::move(component_dependence);
        result_meta.subobject_invocation_dependence = std::move(subobject_dependence);
        result_meta.invocation_dependence = SummarizeInvocationDependence(result_meta.component_invocation_dependence);
    }
    else if (type.kind == Type::Kind::Struct)
    {
        const std::vector<uint32_t>& member_type_ids = struct_members_.at(type_id);

        std::vector<InvocationDependence> component_dependence(member_type_ids.size(), InvocationDependence::Invariant);

        std::vector<SubobjectInvocationDependenceEntry> subobject_dependence;
        for (uint32_t member = 0; member < member_type_ids.size(); ++member)
        {
            AppendUniformSubobjectInvocationDependenceForType(
                subobject_dependence,
                std::vector<uint32_t>{ member },
                member_type_ids[member],
                InvocationDependence::Invariant);
        }

        ValueMetadata& result_meta = value_meta_[result_id];
        result_meta.component_invocation_dependence = std::move(component_dependence);
        result_meta.subobject_invocation_dependence = std::move(subobject_dependence);
        result_meta.invocation_dependence = SummarizeInvocationDependence(result_meta.component_invocation_dependence);
    }
    else if (type.kind == Type::Kind::Array)
    {
        const uint64_t element_count = GetArrayLength(type.array.length_id);

        std::vector<InvocationDependence> component_dependence(element_count, InvocationDependence::Invariant);

        std::vector<SubobjectInvocationDependenceEntry> subobject_dependence;
        for (uint32_t element = 0; element < element_count; ++element)
        {
            AppendUniformSubobjectInvocationDependenceForType(
                subobject_dependence,
                std::vector<uint32_t>{ element },
                type.array.elem_type_id,
                InvocationDependence::Invariant);
        }

        ValueMetadata& result_meta = value_meta_[result_id];
        result_meta.component_invocation_dependence = std::move(component_dependence);
        result_meta.subobject_invocation_dependence = std::move(subobject_dependence);
        result_meta.invocation_dependence = SummarizeInvocationDependence(result_meta.component_invocation_dependence);
    }
}

void SPIRVSimulator::Op_AtomicIAdd(const Instruction& instruction)
{
    /*
    OpAtomicIAdd

    Perform the following steps atomically with respect to any other atomic accesses within Memory to the same location:
    1) load through Pointer to get an Original Value,
    2) get a New Value by integer addition of Original Value and Value, and
    3) store the New Value back through Pointer.

    The instruction’s result is the Original Value.

    Result Type must be an integer type scalar.

    The type of Value must be the same as Result Type.
    The type of the value pointed to by Pointer must be the same as Result Type.

    Memory is a memory Scope.
    */
    assert(instruction.opcode == spv::Op::OpAtomicIAdd);

    uint32_t result_id  = instruction.words[2];
    uint32_t pointer_id = instruction.words[3];
    uint32_t value_id   = instruction.words[6];

    PointerV pointer = std::get<PointerV>(GetValue(pointer_id));
    const std::optional<Value> pointee_value = ReadPointer(pointer);
    if (!pointee_value)
    {
        return;
    }
    const Value& pointee_val  = *pointee_value;
    const Value& source_value = GetValue(value_id);

    Value result;
    if (std::holds_alternative<uint64_t>(pointee_val) && std::holds_alternative<uint64_t>(source_value))
    {
        result = std::get<uint64_t>(pointee_val) + std::get<uint64_t>(source_value);
    }
    else if (std::holds_alternative<int64_t>(pointee_val) && std::holds_alternative<int64_t>(source_value))
    {
        result = std::get<int64_t>(pointee_val) + std::get<int64_t>(source_value);
    }
    else
    {
        assertxc("Invalid type match in Op_AtomicIAdd, must be same type scalar integers");
    }

    if (!WritePointer(pointer, result))
    {
        return;
    }
    SetValue(result_id, pointee_val);

    TransferFlagsFromPointee(result_id, pointer);
    TransferFlagsToPointee(pointer, value_id);
}

void SPIRVSimulator::Op_AtomicISub(const Instruction& instruction)
{
    /*
    OpAtomicISub

    Perform the following steps atomically with respect to any other atomic accesses within Memory to the same location:
    1) load through Pointer to get an Original Value,
    2) get a New Value by integer subtraction of Value from Original Value, and
    3) store the New Value back through Pointer.

    The instruction’s result is the Original Value.

    Result Type must be an integer type scalar.

    The type of Value must be the same as Result Type.
    The type of the value pointed to by Pointer must be the same as Result Type.

    Memory is a memory Scope.
    */
    assert(instruction.opcode == spv::Op::OpAtomicISub);

    uint32_t result_id  = instruction.words[2];
    uint32_t pointer_id = instruction.words[3];
    uint32_t value_id   = instruction.words[6];

    PointerV pointer = std::get<PointerV>(GetValue(pointer_id));
    const std::optional<Value> pointee_value = ReadPointer(pointer);
    if (!pointee_value)
    {
        return;
    }
    const Value& pointee_val  = *pointee_value;
    const Value& source_value = GetValue(value_id);

    uint64_t t_flags = SPS_FLAG_IS_ARBITRARY | SPS_FLAG_UNINITIALIZED;

    // If we have a free case, that means we can assume any value, and should take care to avoid some common
    // pitfalls for uninitialized values
    bool free_case = HasFlagsPointee(pointer, t_flags) || HasFlags(value_id, t_flags);

    Value result;
    if (std::holds_alternative<uint64_t>(pointee_val) && std::holds_alternative<uint64_t>(source_value))
    {
        uint64_t base_value = std::get<uint64_t>(pointee_val);
        uint64_t sub_value = std::get<uint64_t>(source_value);
        if (free_case)
        {
            // Avoids wrapping which can lead to really long loops
            if (base_value < sub_value)
            {
                result = 0;
            }
        }
        else
        {
            result = base_value - sub_value;
        }
    }
    else if (std::holds_alternative<int64_t>(pointee_val) && std::holds_alternative<int64_t>(source_value))
    {
        result = std::get<int64_t>(pointee_val) - std::get<int64_t>(source_value);
    }
    else
    {
        assertxc("Invalid type match in Op_AtomicISub, must be same type scalar integers");
    }

    if (!WritePointer(pointer, result))
    {
        return;
    }
    SetValue(result_id, pointee_val);

    TransferFlagsFromPointee(result_id, pointer);
    TransferFlagsToPointee(pointer, value_id);
}

void SPIRVSimulator::Op_AtomicExchange(const Instruction& instruction)
{
    /*
    OpAtomicExchange

    Perform the following steps atomically with respect to any other atomic accesses within Memory to the same location:
    1) load through Pointer to get an Original Value,
    2) get a New Value from copying Value, and
    3) store the New Value back through Pointer.

    The instruction’s result is the Original Value.

    Result Type must be a scalar of integer type or floating-point type.

    The type of Value must be the same as Result Type. The type of the value pointed to by Pointer must be the same as Result Type.

    Memory is a memory Scope.
    */
    assert(instruction.opcode == spv::Op::OpAtomicExchange);

    uint32_t type_id    = instruction.words[1];
    uint32_t result_id  = instruction.words[2];
    uint32_t pointer_id = instruction.words[3];
    uint32_t scope_id   = instruction.words[4];
    uint32_t sem_id     = instruction.words[5];
    uint32_t value_id   = instruction.words[6];
    (void)scope_id;
    (void)sem_id;

    const Type&  type        = GetTypeByTypeId(type_id);
    const Value& pointer_val = GetValue(pointer_id);
    const Value& value       = GetValue(value_id);

    assertmc(std::holds_alternative<PointerV>(pointer_val),
            "Pointer operand is not a pointer in Op_AtomicExchange");
    assertmc(type.kind == Type::Kind::Int, "Result type is not int in Op_AtomicExchange");

    const PointerV& pointer = std::get<PointerV>(pointer_val);
    const std::optional<Value> pointee_value = ReadPointer(pointer);
    if (!pointee_value)
    {
        return;
    }
    const Value& pointee_val = *pointee_value;

    assertmc(std::holds_alternative<uint64_t>(pointee_val) || std::holds_alternative<int64_t>(pointee_val) || std::holds_alternative<double>(pointee_val),
            "Operand type is not int or float in Op_AtomicExchange");

    if (!WritePointer(pointer, value))
    {
        return;
    }
    SetValue(result_id, pointee_val);

    TransferFlagsFromPointee(result_id, pointer);
    TransferFlagsToPointee(pointer_id, value_id);
}

void SPIRVSimulator::Op_Select(const Instruction& instruction)
{
    /*
    OpSelect

    Select between two objects. Before version 1.4, results are only computed per component.
    Before version 1.4, Result Type must be a pointer, scalar, or vector.
    Starting with version 1.4, Result Type can additionally be a composite type other than a vector.
    The types of Object 1 and Object 2 must be the same as Result Type.
    Condition must be a scalar or vector of Boolean type.
    If Condition is a scalar and true, the result is Object 1. If Condition is a scalar and false, the result is
    Object 2.

    If Condition is a vector, Result Type must be a vector with the same number of components as
    Condition and the result is a mix of Object 1 and Object 2: If a component of Condition is true, the corresponding
    component in the result is taken from Object 1, otherwise it is taken from Object 2.
    */
    assert(instruction.opcode == spv::Op::OpSelect);

    uint32_t type_id      = instruction.words[1];
    uint32_t result_id    = instruction.words[2];
    uint32_t condition_id = instruction.words[3];
    uint32_t obj_1_id     = instruction.words[4];
    uint32_t obj_2_id     = instruction.words[5];

    constexpr uint32_t kSpirvVersion14 = (1u << 16u) | (4u << 8u);

    const Type&  result_type    = GetTypeByTypeId(type_id);
    const Type&  condition_type = GetTypeByResultId(condition_id);
    const Value& condition_val  = GetValue(condition_id);
    const Value& val_op1        = GetValue(obj_1_id);
    const Value& val_op2        = GetValue(obj_2_id);

    const bool result_type_allowed_before_1_4 = result_type.kind == Type::Kind::Pointer ||
                                                result_type.kind == Type::Kind::BoolT ||
                                                result_type.kind == Type::Kind::Int ||
                                                result_type.kind == Type::Kind::Float ||
                                                result_type.kind == Type::Kind::Vector;
    assertmc(spirv_version_ >= kSpirvVersion14 || result_type_allowed_before_1_4,
             "Before SPIR-V 1.4, OpSelect result type must be a pointer, scalar, or vector");

    uint32_t selected_object_id = 0;

    if (condition_type.kind == Type::Kind::Vector)
    {
        const Type& condition_elem_type = GetTypeByTypeId(condition_type.vector.elem_type_id);
        assertmc(condition_elem_type.kind == Type::Kind::BoolT,
                 "OpSelect vector condition components must be Boolean");
        assertmc(result_type.kind == Type::Kind::Vector,
                 "A vector OpSelect condition requires a vector result");
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(condition_val),
                 "OpSelect vector condition does not contain a vector value");
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                     std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                 "OpSelect vector operands do not contain vector values");

        const auto& cond_vec = std::get<std::shared_ptr<VectorV>>(condition_val);
        const auto& vec1     = std::get<std::shared_ptr<VectorV>>(val_op1);
        const auto& vec2     = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc(condition_type.vector.elem_count == result_type.vector.elem_count &&
                     cond_vec->elems.size() == result_type.vector.elem_count &&
                     vec1->elems.size() == result_type.vector.elem_count &&
                     vec2->elems.size() == result_type.vector.elem_count,
                 "OpSelect vector condition, operands, and result have different lengths");

        const ValueMetadata& obj_1_meta = value_meta_[obj_1_id];
        const ValueMetadata& obj_2_meta = value_meta_[obj_2_id];
        const bool track_component_ranges =
            !obj_1_meta.component_ranges.empty() || !obj_2_meta.component_ranges.empty();

        std::vector<DenseValueRangeInfo> result_component_ranges;
        if (track_component_ranges)
        {
            result_component_ranges.reserve(result_type.vector.elem_count);
        }

        auto result_vec = std::make_shared<VectorV>();
        result_vec->elems.reserve(result_type.vector.elem_count);

        bool accessed_obj_1 = false;
        bool accessed_obj_2 = false;

        for (uint32_t i = 0; i < result_type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<uint64_t>(cond_vec->elems[i]),
                     "OpSelect vector condition component is not Boolean");

            const bool select_obj_1 = std::get<uint64_t>(cond_vec->elems[i]) != 0;
            const auto& selected_vec = select_obj_1 ? vec1 : vec2;
            const ValueMetadata& selected_meta = select_obj_1 ? obj_1_meta : obj_2_meta;

            result_vec->elems.push_back(selected_vec->elems[i]);
            accessed_obj_1 |= select_obj_1;
            accessed_obj_2 |= !select_obj_1;

            if (track_component_ranges)
            {
                if (i < selected_meta.component_ranges.size())
                {
                    result_component_ranges.push_back(selected_meta.component_ranges[i]);
                }
                else
                {
                    result_component_ranges.push_back(DenseValueRangeInfo{});
                }
            }
        }

        SetValue(result_id, result_vec);
        if (track_component_ranges)
        {
            value_meta_[result_id].component_ranges = std::move(result_component_ranges);
        }

        if (accessed_obj_1)
        {
            TransferFlags(result_id, obj_1_id);
        }
        if (accessed_obj_2)
        {
            TransferFlags(result_id, obj_2_id);
        }
    }
    else
    {
        assertmc(condition_type.kind == Type::Kind::BoolT,
                 "OpSelect condition must be a Boolean scalar or Boolean vector");
        assertmc(std::holds_alternative<uint64_t>(condition_val),
                 "Scalar OpSelect condition does not contain a Boolean value");
        assertmc(result_type.kind != Type::Kind::Vector || spirv_version_ >= kSpirvVersion14,
                 "Scalar OpSelect condition with a vector result requires SPIR-V 1.4 or later");

        selected_object_id = std::get<uint64_t>(condition_val) ? obj_1_id : obj_2_id;
        const Value& selected_value = selected_object_id == obj_1_id ? val_op1 : val_op2;

        // A scalar condition selects one complete object, so metadata and
        // stored-value provenance come from the same selected object.
        SetValue(result_id, selected_value);
        CopyNonFlagValueMetadata(result_id, selected_object_id);
        TransferFlags(result_id, selected_object_id);
    }

    TransferFlags(result_id, condition_id);

    bool changed_trace_state = false;
    if (result_type.kind == Type::Kind::Pointer)
    {
        assertmc(selected_object_id != 0,
                 "Pointer OpSelect result must come from a scalar condition");

        auto stored_it = values_stored_.find(selected_object_id);
        if (stored_it != values_stored_.end())
        {
            StoredValueRecord stored_value = stored_it->second;
            values_stored_[result_id] = std::move(stored_value);
            changed_trace_state = true;
        }
        else if (values_stored_.erase(result_id) != 0)
        {
            changed_trace_state = true;
        }
    }
    else if (values_stored_.erase(result_id) != 0)
    {
        // Non-pointer results must not retain pointer provenance.
        changed_trace_state = true;
    }

    if (changed_trace_state)
    {
        InvalidateDataSourceTraceCache();
    }
}

void SPIRVSimulator::Op_IEqual(const Instruction& instruction)
{
    /*
    OpIEqual

    Integer comparison for equality.
    Result Type must be a scalar or vector of Boolean type.
    The type of Operand 1 and Operand 2 must be a scalar or vector of integer type.
    They must have the same component width, and they must have the same number of components as Result Type.
    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpIEqual);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];

    const Type& type = GetTypeByTypeId(type_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        const Value& val_op1 = GetValue(instruction.words[3]);
        const Value& val_op2 = GetValue(instruction.words[4]);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands not of vector type in Op_IEqual");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands not of equal/correct length in Op_IEqual");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            Value elem_result;

            if (std::holds_alternative<uint64_t>(vec1->elems[i]) && std::holds_alternative<uint64_t>(vec2->elems[i]))
            {
                elem_result = (uint64_t)(std::get<uint64_t>(vec1->elems[i]) == std::get<uint64_t>(vec2->elems[i]));
            }
            else if (std::holds_alternative<uint64_t>(vec1->elems[i]) &&
                     std::holds_alternative<int64_t>(vec2->elems[i]))
            {
                elem_result =
                    (uint64_t)(std::get<uint64_t>(vec1->elems[i]) == (uint64_t)std::get<int64_t>(vec2->elems[i]));
            }
            else if (std::holds_alternative<int64_t>(vec1->elems[i]) && std::holds_alternative<int64_t>(vec2->elems[i]))
            {
                elem_result = (uint64_t)((uint64_t)std::get<int64_t>(vec1->elems[i]) ==
                                         (uint64_t)std::get<int64_t>(vec2->elems[i]));
            }
            else if (std::holds_alternative<int64_t>(vec1->elems[i]) &&
                     std::holds_alternative<uint64_t>(vec2->elems[i]))
            {
                elem_result =
                    (uint64_t)((uint64_t)std::get<int64_t>(vec1->elems[i]) == std::get<uint64_t>(vec2->elems[i]));
            }
            else
            {
                assertxc(
                    "Could not find valid parameter type combination for Op_IEqual vector operand");
            }

            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Int || type.kind == Type::Kind::BoolT)
    {
        const Value& op1 = GetValue(instruction.words[3]);
        const Value& op2 = GetValue(instruction.words[4]);

        Value result;
        if (std::holds_alternative<uint64_t>(op1) && std::holds_alternative<uint64_t>(op2))
        {
            result = (uint64_t)(std::get<uint64_t>(op1) == std::get<uint64_t>(op2));
        }
        else if (std::holds_alternative<uint64_t>(op1) && std::holds_alternative<int64_t>(op2))
        {
            result = (uint64_t)(std::get<uint64_t>(op1) == (uint64_t)std::get<int64_t>(op2));
        }
        else if (std::holds_alternative<int64_t>(op1) && std::holds_alternative<int64_t>(op2))
        {
            result = (uint64_t)((uint64_t)std::get<int64_t>(op1) == (uint64_t)std::get<int64_t>(op2));
        }
        else if (std::holds_alternative<int64_t>(op1) && std::holds_alternative<uint64_t>(op2))
        {
            result = (uint64_t)((uint64_t)std::get<int64_t>(op1) == std::get<uint64_t>(op2));
        }
        else
        {
            assertx("Could not find valid parameter type combination for Op_IEqual");
        }

        SetValue(result_id, result);
    }
    else
    {
        std::cout << (uint32_t)type.kind << std::endl;
        assertxc("Invalid result type for Op_IEqual, must be vector or int");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_CompositeInsert(const Instruction& instruction)
{
    /*
    OpCompositeInsert

    Make a copy of a composite object, while modifying one part of it.
    Result Type must be the same type as Composite.

    Object is the object to use as the modified part.
    Composite is the composite to copy all but the modified part from.
    Indexes walk the type hierarchy of Composite to the desired depth, potentially down to component granularity,
    to select the part to modify. All indexes must be in bounds. All composite constituents use zero-based numbering,
    as described by their OpType…​ instruction.
    The type of the part selected to modify must match the type of Object. Each index is an unsigned 32-bit integer.
    */
    assert(instruction.opcode == spv::Op::OpCompositeInsert);
    assertmc(instruction.word_count > 5, "SPIRV simulator: Empty composite insert path");

    uint32_t result_id    = instruction.words[2];
    uint32_t obj_id       = instruction.words[3];
    uint32_t composite_id = instruction.words[4];

    const Value& source_composite = GetValue(composite_id);
    Value        composite_copy   = CopyValue(source_composite);

    Value* current_composite = &composite_copy;
    for (uint32_t i = 5; i < instruction.word_count; ++i)
    {
        uint32_t literal_index = instruction.words[i];

        if (std::holds_alternative<std::shared_ptr<AggregateV>>(*current_composite))
        {
            auto agg = std::get<std::shared_ptr<AggregateV>>(*current_composite);

            assertmc(literal_index < agg->elems.size(), "Aggregate index OOB");

            current_composite = &agg->elems[literal_index];
        }
        else if (std::holds_alternative<std::shared_ptr<VectorV>>(*current_composite))
        {
            auto vec = std::get<std::shared_ptr<VectorV>>(*current_composite);

            assertmc(literal_index < vec->elems.size(), "Vector index OOB");

            current_composite = &vec->elems[literal_index];
        }
        else if (std::holds_alternative<std::shared_ptr<MatrixV>>(*current_composite))
        {
            auto matrix = std::get<std::shared_ptr<MatrixV>>(*current_composite);

            assertmc(literal_index < matrix->cols.size(), "Matrix index OOB");

            current_composite = &matrix->cols[literal_index];
        }
        else
        {
            assertxc("Pointer dereference into non-composite object");
        }
    }

    const Value& source_object = GetValue(obj_id);
    *current_composite         = CopyValue(source_object);
    SetValue(result_id, composite_copy);

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);

    // Copy all base metadata first; the affected range and dependence entries
    // are replaced below.
    CopyNonFlagValueMetadata(result_id, composite_id);
    CopyInvocationDependenceMetadata(result_id, composite_id);

    // The literal indexes form the logical path of the replaced subobject.
    std::vector<uint32_t> insert_prefix;
    insert_prefix.reserve(instruction.word_count - 5);
    for (uint32_t i = 5; i < instruction.word_count; ++i)
    {
        insert_prefix.push_back(instruction.words[i]);
    }

    ValueMetadata& result_meta = value_meta_[result_id];
    const Type&    result_type = GetTypeByResultId(result_id);
    const uint32_t direct_component_index = insert_prefix[0];

    const ValueMetadata& base_meta = value_meta_[composite_id];
    const ValueMetadata& object_meta = value_meta_[obj_id];
    const InvocationDependence old_direct_summary = GetDirectComponentInvocationDependence(base_meta, direct_component_index);

    // A whole-value Invariant proves that missing base components are Invariant;
    // otherwise they must remain Unknown.
    const InvocationDependence missing_base_component =
        base_meta.invocation_dependence == InvocationDependence::Invariant
            ? InvocationDependence::Invariant
            : InvocationDependence::Unknown;

    // A vector root stores scalar metadata in component arrays, not subobject entries.
    if (result_type.kind == Type::Kind::Vector && insert_prefix.size() == 1)
    {
        if (result_meta.component_ranges.size() < result_type.vector.elem_count)
        {
            result_meta.component_ranges.resize(result_type.vector.elem_count);
        }

        if (direct_component_index < result_meta.component_ranges.size())
        {
            if (object_meta.value_range.valid)
            {
                result_meta.component_ranges[direct_component_index] = object_meta.value_range;
            }
            else
            {
                result_meta.component_ranges[direct_component_index] = DenseValueRangeInfo{};
            }
        }

        result_meta.component_invocation_dependence.resize(result_type.vector.elem_count, missing_base_component);
        if (direct_component_index < result_meta.component_invocation_dependence.size())
        {
            result_meta.component_invocation_dependence[direct_component_index] = object_meta.invocation_dependence;
        }

        result_meta.invocation_dependence = SummarizeInvocationDependence(result_meta.component_invocation_dependence);

        return;
    }

    assertmc(result_type.kind != Type::Kind::Vector,
             "SPIRV simulator: Vector OpCompositeInsert path must contain exactly one index");

    // Non-vector aggregate roots store scalar leaves as subobject paths.
    EraseSubobjectScalarRangesByPrefix(result_meta.subobject_scalar_ranges, insert_prefix);
    AppendSubobjectScalarRangesFromValue(result_meta.subobject_scalar_ranges, insert_prefix, obj_id);

    EraseSubobjectInvocationDependenceByPrefix(result_meta.subobject_invocation_dependence, insert_prefix);
    AppendSubobjectInvocationDependenceFromValue(result_meta.subobject_invocation_dependence, insert_prefix, obj_id);

    uint32_t direct_component_count = 0;
    uint32_t direct_component_type_id = 0;
    if (result_type.kind == Type::Kind::Matrix)
    {
        direct_component_count = result_type.matrix.col_count;
        direct_component_type_id = result_type.matrix.col_type_id;
    }
    else if (result_type.kind == Type::Kind::Struct)
    {
        direct_component_count = static_cast<uint32_t>(struct_members_.at(GetTypeID(result_id)).size());
        direct_component_type_id = struct_members_.at(GetTypeID(result_id))[direct_component_index];
    }
    else if (result_type.kind == Type::Kind::Array)
    {
        direct_component_count = static_cast<uint32_t>(GetArrayLength(result_type.array.length_id));
        direct_component_type_id = result_type.array.elem_type_id;
    }
    else if (result_type.kind == Type::Kind::RuntimeArray)
    {
        // Runtime arrays have no type-level length; use the current concrete aggregate shape.
        const Value& result_value = GetValue(result_id);
        assertmc(std::holds_alternative<std::shared_ptr<AggregateV>>(result_value),
                 "SPIRV simulator: RuntimeArray result is not an aggregate");
        direct_component_count = static_cast<uint32_t>(
            std::get<std::shared_ptr<AggregateV>>(result_value)->elems.size());
        direct_component_type_id = result_type.array.elem_type_id;
    }
    result_meta.component_invocation_dependence.resize(direct_component_count, missing_base_component);

    if (insert_prefix.size() == 1)
    {
        // A direct replacement takes the inserted object's top-level summary as-is.
        result_meta.component_invocation_dependence[direct_component_index] = object_meta.invocation_dependence;
        result_meta.invocation_dependence = SummarizeInvocationDependence(result_meta.component_invocation_dependence);
        return;
    }

    // Enumerate every scalar leaf in the affected direct component so that
    // missing unchanged leaves still participate in its rebuilt summary.
    std::vector<SubobjectInvocationDependenceEntry> expected_leaves;
    AppendUniformSubobjectInvocationDependenceForType(
        expected_leaves,
        { direct_component_index },
        direct_component_type_id,
        InvocationDependence::Unknown);

    std::vector<InvocationDependence> component_inputs;
    component_inputs.reserve(expected_leaves.size() + 1);

    for (const auto& expected_leaf : expected_leaves)
    {
        // The inserted subtree is represented once by its top-level summary below.
        if (PathStartsWith(expected_leaf.path, insert_prefix)) { continue; }

        InvocationDependence leaf_dependence = InvocationDependence::Unknown;
        // A missing unchanged leaf is provably Invariant only when the old direct component was Invariant.
        if (!TryGetSubobjectInvocationDependence(result_meta.subobject_invocation_dependence, expected_leaf.path, leaf_dependence) &&
            old_direct_summary == InvocationDependence::Invariant)
        {
            leaf_dependence = InvocationDependence::Invariant;
        }
        component_inputs.push_back(leaf_dependence);
    }
    if (expected_leaves.empty())
    {
        // Runtime arrays and unsupported component types have no type-level leaf shape;
        // retain a conservative summary for the unchanged portion.
        component_inputs.push_back(
            old_direct_summary == InvocationDependence::Invariant
                ? InvocationDependence::Invariant
                : InvocationDependence::Unknown);
    }
    // Treat the inserted scalar or aggregate subtree as one summary input.
    component_inputs.push_back(object_meta.invocation_dependence);

    // Rebuild the affected direct component, then the complete result summary.
    result_meta.component_invocation_dependence[direct_component_index] = SummarizeInvocationDependence(component_inputs);
    result_meta.invocation_dependence = SummarizeInvocationDependence(result_meta.component_invocation_dependence);
}

void SPIRVSimulator::Op_Transpose(const Instruction& instruction)
{
    /*

    OpTranspose

    Transpose a matrix.
    Result Type must be an OpTypeMatrix.
    Matrix must be an object of type OpTypeMatrix. The number of columns and the column size of Matrix must be the
    reverse of those in Result Type. The types of the scalar components in Matrix and Result Type must be the same.

    Matrix must have of type of OpTypeMatrix.
    */
    assert(instruction.opcode == spv::Op::OpTranspose);

    uint32_t    type_id   = instruction.words[1];
    uint32_t    result_id = instruction.words[2];
    uint32_t    matrix_id = instruction.words[3];
    const Type& type      = GetTypeByTypeId(type_id);

    assertmc(type.kind == Type::Kind::Matrix, "Non-matrix type given to Op_Transpose");
    assertmc(type.matrix.col_count > 0, "Matrix type with no columns encountered");

    const Type& col_type = GetTypeByTypeId(type.matrix.col_type_id);
    assertmc(col_type.kind == Type::Kind::Vector,
            "Non-vector column type in matrix type given to Op_Transpose");
    assertmc(col_type.vector.elem_count > 0, "Vector type with no elements encountered");

    Value source_matrix_value = GetValue(matrix_id);
    assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(source_matrix_value),
            "Simulator value does not hold a MatrixV shared pointer in Op_Transpose");

    std::shared_ptr<MatrixV> new_matrix    = std::make_shared<MatrixV>();
    std::shared_ptr<MatrixV> source_matrix = std::get<std::shared_ptr<MatrixV>>(source_matrix_value);
    assertmc(source_matrix->cols.size() == col_type.vector.elem_count,
            "Column vs row mismatch in Op_Transpose");

    for (uint64_t target_column = 0; target_column < type.matrix.col_count; ++target_column)
    {
        std::shared_ptr<VectorV> new_column = std::make_shared<VectorV>();

        for (uint64_t source_column = 0; source_column < col_type.vector.elem_count; ++source_column)
        {
            assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(source_matrix->cols[source_column]),
                    "Simulator value does not hold a vectorV in Matrix shared pointer in Op_Transpose");

            const std::shared_ptr<VectorV>& source_col = std::get<std::shared_ptr<VectorV>>(source_matrix->cols[source_column]);

            assertmc((source_col->elems.size() == type.matrix.col_count),
                     "length of column in source matrix mismatch number of column of target Matrix");

            new_column->elems.push_back(CopyValue(source_col->elems[target_column]));
        }

        new_matrix->cols.push_back(new_column);
    }

    SetValue(result_id, new_matrix);

    TransferFlags(result_id, instruction.words[3]);
}

void SPIRVSimulator::Op_FNegate(const Instruction& instruction)
{
    /*
    OpFNegate

    Inverts the sign bit of Operand. (Note, however, that OpFNegate is still considered a floating-point instruction,
    and so is subject to the general floating-point rules regarding, for example, subnormals and NaN propagation).

    Result Type must be a scalar or vector of floating-point type.
    The type of Operand must be the same as Result Type.
    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpFNegate);

    uint32_t type_id    = instruction.words[1];
    uint32_t result_id  = instruction.words[2];
    uint32_t operand_id = instruction.words[3];

    const Type&  type   = GetTypeByTypeId(type_id);
    const Value& val_op = GetValue(operand_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op),
                "Operand not of vector type");

        auto vec = std::get<std::shared_ptr<VectorV>>(val_op);

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            double elem_result = -1.0 * std::get<double>(vec->elems[i]);
            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Float)
    {
        assertmc(std::holds_alternative<double>(val_op), "Operands not of float type");

        Value result = -1.0 * std::get<double>(val_op);

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::CooperativeMatrixKHR)
    {
        Type component_type = GetTypeByTypeId(type.coopMatrix.component_type_id);
        assertm(component_type.kind == Type::Kind::Float, "Matrix elements must be float");

        assertm(std::holds_alternative<std::shared_ptr<MatrixV>>(val_op),
                "Operand not a CooperativeMatrix type");
        std::shared_ptr<MatrixV> mat = std::get<std::shared_ptr<MatrixV>>(val_op);

        uint64_t col_count = std::get<uint64_t>(GetValue(type.coopMatrix.col_count_id));
        uint64_t row_count = std::get<uint64_t>(GetValue(type.coopMatrix.row_count_id));

        std::shared_ptr<MatrixV> result_mat = std::make_shared<MatrixV>();
        result_mat->cols.reserve(col_count);

        for (uint32_t col = 0; col < col_count; ++col)
        {
            // get the column
            std::shared_ptr<VectorV> column = std::get<std::shared_ptr<VectorV>>(mat->cols[col]);
            std::shared_ptr<VectorV> result_col = std::make_shared<VectorV>();
            //  iterate through column
            for (uint32_t row = 0; row < row_count; ++row)
            {
                double result_elem = 0 - std::get<double>(column->elems[row]);
                result_col->elems.push_back(Value(result_elem));
            }
            result_mat->cols.push_back(result_col);
        }

        SetValue(result_id, result_mat);
    }
    else
    {
        std::cout << GetTypeString(type) << std::endl;
        assertxc("Invalid result type, must be vector or float");
    }

    TransferFlags(result_id, instruction.words[3]);
}

void SPIRVSimulator::Op_MatrixTimesScalar(const Instruction& instruction)
{
    /*
    OpMatrixTimesScalar

    Linear-algebraic Matrix X Scalar.
    */
    assert(instruction.opcode == spv::Op::OpMatrixTimesScalar);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t matrix_id = instruction.words[3];
    uint32_t scalar_id = instruction.words[4];

    const Type& type        = GetTypeByTypeId(type_id);
    const Type& matrix_type = GetTypeByResultId(matrix_id);
    const Type& scalar_type = GetTypeByResultId(scalar_id);

    assertmc(type.kind == Type::Kind::Matrix || type.kind == Type::Kind::CooperativeMatrixKHR,
            "Result is not a matrix");
    assertmc(matrix_type.kind == Type::Kind::Matrix || matrix_type.kind == Type::Kind::CooperativeMatrixKHR,
            "First operand is not a matrix");
    assertmc(scalar_type.kind == Type::Kind::Float || scalar_type.kind == Type::Kind::Int,
            "Second operand is not a floating point scalar");

    switch (type.kind) {
        case Type::Kind::Matrix:
        {
            const Type& col_type = GetTypeByTypeId(type.matrix.col_type_id);
            const Type& elem_type = GetTypeByTypeId(col_type.vector.elem_type_id);
            assertmc(elem_type.kind == Type::Kind::Float || elem_type.kind == Type::Kind::Int,
                    "result element type is neither INT nor FLOAT");
            assertmc(matrix_type.matrix.col_count == type.matrix.col_count,
                    "Matrix operand does not match result column count");
            break;
        }
        case Type::Kind::CooperativeMatrixKHR:
        {
            const Type& col_type = GetTypeByTypeId(type.coopMatrix.component_type_id);
            assertmc(col_type.kind == Type::Kind::Float || col_type.kind == Type::Kind::Int,
                    "result element type is neither INT nor FLOAT");

            assertmc(GetValue(matrix_type.coopMatrix.col_count_id) == GetValue(type.coopMatrix.col_count_id),
                    "coopMatrix operand does not match result column count");
            break;
        }
    }

    Value result_matrix = MakeDefault(type_id);

    SetValue(result_id, result_matrix);
    SetIsArbitrary(result_id);

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_UGreaterThan(const Instruction& instruction)
{
    /*
    OpUGreaterThan

    Unsigned-integer comparison if Operand 1 is greater than Operand 2.

    Result Type must be a scalar or vector of Boolean type.

    The type of Operand 1 and Operand 2 must be a scalar or vector of integer type.
    They must have the same component width, and they must have the same number of components as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpUGreaterThan);

    uint32_t type_id     = instruction.words[1];
    uint32_t result_id   = instruction.words[2];
    uint32_t operand1_id = instruction.words[3];
    uint32_t operand2_id = instruction.words[4];

    Type         type    = GetTypeByTypeId(type_id);
    const Value& val_op1 = GetValue(operand1_id);
    const Value& val_op2 = GetValue(operand2_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands set to be vector type, but they are not, illegal input parameters");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<uint64_t>(vec1->elems[i]) &&
                        std::holds_alternative<uint64_t>(vec1->elems[i]),
                    "Found non-unsigned integer operand in vector operands");

            Value elem_result = (uint64_t)(std::get<uint64_t>(vec1->elems[i]) > std::get<uint64_t>(vec2->elems[i]));
            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        Value result = (uint64_t)(std::get<uint64_t>(val_op1) > std::get<uint64_t>(val_op2));
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or bool");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_FOrdLessThan(const Instruction& instruction)
{
    /*

    OpFOrdLessThan

    Floating-point comparison if operands are ordered and Operand 1 is less than Operand 2.
    Result Type must be a scalar or vector of Boolean type.
    The type of Operand 1 and Operand 2 must be a scalar or vector of floating-point type.
    They must have the same type, and they must have the same number of components as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpFOrdLessThan);

    uint32_t type_id     = instruction.words[1];
    uint32_t result_id   = instruction.words[2];
    uint32_t operand1_id = instruction.words[3];
    uint32_t operand2_id = instruction.words[4];

    Type         type    = GetTypeByTypeId(type_id);
    const Value& val_op1 = GetValue(operand1_id);
    const Value& val_op2 = GetValue(operand2_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands set to be vector type, but they are not, illegal input parameters");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<double>(vec1->elems[i]) && std::holds_alternative<double>(vec2->elems[i]),
                    "Found non-floating point operand in vector operands");

            Value elem_result = (uint64_t)(std::get<double>(vec1->elems[i]) < std::get<double>(vec2->elems[i]));
            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        Value result = (uint64_t)(std::get<double>(val_op1) < std::get<double>(val_op2));
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type in, must be vector or float");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_FOrdLessThanEqual(const Instruction& instruction)
{
    /*
    OpFOrdLessThanEqual

    Floating-point comparison if operands are ordered and Operand 1 is less than or equal to Operand 2.
    Result Type must be a scalar or vector of Boolean type.
    The type of Operand 1 and Operand 2 must be a scalar or vector of floating-point type.
    They must have the same type, and they must have the same number of components as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpFOrdLessThanEqual);

    uint32_t type_id     = instruction.words[1];
    uint32_t result_id   = instruction.words[2];
    uint32_t operand1_id = instruction.words[3];
    uint32_t operand2_id = instruction.words[4];

    Type         type    = GetTypeByTypeId(type_id);
    const Value& val_op1 = GetValue(operand1_id);
    const Value& val_op2 = GetValue(operand2_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands set to be vector type, but they are not, illegal input parameters");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<double>(vec1->elems[i]) && std::holds_alternative<double>(vec2->elems[i]),
                    "Found non-floating point operand in vector operands");

            Value elem_result = (uint64_t)(std::get<double>(vec1->elems[i]) <= std::get<double>(vec2->elems[i]));
            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        Value result = (uint64_t)(std::get<double>(val_op1) <= std::get<double>(val_op2));
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or float");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_Switch(const Instruction& instruction)
{
    /*
    OpSwitch

    Multi-way branch to one of the operand label <id>.
    Selector must have a type of OpTypeInt. Selector is compared for equality to the Target literals.
    Default must be the <id> of a label. If Selector does not equal any of the Target literals,
    control flow branches to the Default label <id>.

    Target must be alternating scalar integer literals and the <id> of a label.
    If Selector equals a literal, control flow branches to the following label <id>.
    It is invalid for any two literal to be equal to each other.
    If Selector does not equal any literal, control flow branches to the Default label <id>.
    Each literal is interpreted with the type of Selector: The bit width of Selector's type is the width
    of each literal's type. If this width is not a multiple of 32-bits and the OpTypeInt Signedness is set to 1,
    the literal values are interpreted as being sign extended.

    This instruction must be the last instruction in a block.
    */
    assert(instruction.opcode == spv::Op::OpSwitch);
    assert(!call_stack_.empty() && call_stack_.back().pc != 0);

    const size_t control_instruction_index = call_stack_.back().pc - 1;
    uint32_t     selector_id               = instruction.words[1];
    uint32_t     default_id                = instruction.words[2];

    const Type& selector_type = GetTypeByResultId(selector_id);
    assertmc(selector_type.kind == Type::Kind::Int,
             "OpSwitch selector must have integer type");
    assertmc(selector_type.scalar.width > 0 && selector_type.scalar.width <= 32,
             "Selector ID uses more than 32 bits, this is not handled at present and should be "
             "implemented");

    const uint64_t selector_mask = selector_type.scalar.width == 32
                                       ? std::numeric_limits<uint32_t>::max()
                                       : ((uint64_t{1} << selector_type.scalar.width) - 1);
    const uint64_t selector_domain_size = uint64_t{1} << selector_type.scalar.width;

    UnorderedSet<uint64_t> case_values;
    case_values.reserve((instruction.word_count - 3) / 2);

    std::vector<uint32_t> targets;
    for (uint32_t i = 3; i + 1 < instruction.word_count; i += 2)
    {
        case_values.insert(static_cast<uint64_t>(instruction.words[i]) & selector_mask);
        uint32_t case_target = instruction.words[i + 1];
        if (std::find(targets.begin(), targets.end(), case_target) == targets.end())
        {
            targets.push_back(case_target);
        }
    }

    const bool default_reachable = case_values.size() < selector_domain_size;
    if (default_reachable && std::find(targets.begin(), targets.end(), default_id) == targets.end())
    {
        targets.insert(targets.begin(), default_id);
    }

    auto set_selector_from_bits = [&](uint64_t selector_bits) {
        selector_bits &= selector_mask;
        if (selector_type.scalar.is_signed)
        {
            const uint64_t sign_bit = uint64_t{1} << (selector_type.scalar.width - 1);
            if ((selector_bits & sign_bit) != 0)
            {
                selector_bits |= ~selector_mask;
            }
            SetValue(selector_id, static_cast<int64_t>(selector_bits), false);
        }
        else
        {
            SetValue(selector_id, selector_bits, false);
        }
    };

    uint32_t forced_target = 0;
    if (ConsumeForcedControlTarget(control_instruction_index, forced_target))
    {
        uint64_t forced_selector = 0;
        bool     found_selector  = false;

        // Prefer an explicit case literal that reaches the requested target.
        for (uint32_t i = 3; i + 1 < instruction.word_count; i += 2)
        {
            if (instruction.words[i + 1] == forced_target)
            {
                forced_selector = instruction.words[i];
                found_selector  = true;
                break;
            }
        }

        // For a default-only target, synthesize a literal that is not present
        // in the switch table. The selector width is limited to 32 bits below,
        // so at least one such value exists unless the module has an
        // impractically large exhaustive table.
        if (!found_selector && forced_target == default_id)
        {
            // The first missing value is at most case_values.size() when the
            // default edge is reachable, so this search is bounded by the
            // number of case literals rather than the selector's full domain.
            for (uint64_t candidate = 0;
                 candidate <= case_values.size() && candidate < selector_domain_size;
                 ++candidate)
            {
                if (!case_values.contains(candidate))
                {
                    forced_selector = candidate;
                    found_selector  = true;
                    break;
                }
            }
        }

        assertmc(found_selector,
                 "Forced OpSwitch target is not one of the instruction targets");

        set_selector_from_bits(forced_selector);

        call_stack_.back().pc = GetInstructionIndexForResultId(forced_target);
        return;
    }

    const Value& selector_value = GetValue(selector_id);
    uint64_t     selector_bits;
    if (std::holds_alternative<uint64_t>(selector_value))
    {
        selector_bits = std::get<uint64_t>(selector_value) & selector_mask;
    }
    else if (std::holds_alternative<int64_t>(selector_value))
    {
        selector_bits = static_cast<uint64_t>(std::get<int64_t>(selector_value)) & selector_mask;
    }
    else
    {
        assertxc("Selector value is not an integer");
        return;
    }

    uint32_t target_label = default_id;
    for (uint32_t i = 3; i + 1 < instruction.word_count; i += 2)
    {
        const uint64_t literal_bits = static_cast<uint64_t>(instruction.words[i]) & selector_mask;
        if (selector_bits == literal_bits)
        {
            target_label = instruction.words[i + 1];
            break;
        }
    }

    const bool selector_is_arbitrary   = ValueIsArbitrary(selector_id);
    const bool under_collapsed_control = IsUnderCollapsedControlFlow();
    const bool collapsed_control_only  = under_collapsed_control && !selector_is_arbitrary;
    if (selector_is_arbitrary || under_collapsed_control)
    {
        if (!speculation_context_)
        {
            speculation_context_ = std::make_shared<SpeculationContext>();
        }

        const auto loop_exit = GetInnermostLoopExitTarget(targets);
        if (loop_exit)
        {
            speculation_context_->collapsed_loop_activations.insert(loop_exit->activation_id);
        }

        bool                  covered_new_edge = false;
        std::vector<uint32_t> fork_targets;
        for (uint32_t candidate_target : targets)
        {
            const bool inserted = speculation_context_->covered_edges
                                      .insert(MakeSpeculationEdgeKey(control_instruction_index,
                                                                     candidate_target))
                                      .second;
            covered_new_edge |= inserted;

            if (inserted && candidate_target != target_label)
            {
                fork_targets.push_back(candidate_target);
            }
        }

        const uint32_t merge_block_id =
            loop_exit ? loop_exit->target : GetStructuredMergeBlock(current_block_id_);
        for (uint32_t fork_target : fork_targets)
        {
            ExecuteSpeculativeFork(control_instruction_index, fork_target, merge_block_id);
        }

        if (loop_exit)
        {
            const uint32_t loop_exit_target = loop_exit->target;
            const bool should_force_exit_now =
                target_label != loop_exit_target &&
                ((!covered_new_edge) || (collapsed_control_only && !fork_targets.empty()));
            if (should_force_exit_now)
            {
                target_label = loop_exit_target;
                speculation_context_->forced_loop_exit_count += 1;

                if (verbose_)
                {
                    std::cout << "Forced exit from collapsed switch loop at block: "
                              << current_block_id_ << std::endl;
                }
            }
        }
    }

    call_stack_.back().pc = GetInstructionIndexForResultId(target_label);
}

void SPIRVSimulator::Op_MatrixTimesVector(const Instruction& instruction)
{
    /*
    OpMatrixTimesVector

    Linear-algebraic Matrix X Vector.

    Result Type must be a vector of floating-point type.
    Matrix must be an OpTypeMatrix whose Column Type is Result Type.
    Vector must be a vector with the same Component Type as the Component Type in Result Type.

    Its number of components must equal the number of columns in Matrix.
    */
    assert(instruction.opcode == spv::Op::OpMatrixTimesVector);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t matrix_id = instruction.words[3];
    uint32_t vector_id = instruction.words[4];

    const Type& type = GetTypeByTypeId(type_id);
    assertmc(type.kind == Type::Kind::Vector, "Result operand is not a vector");
    assertmc(GetTypeByResultId(matrix_id).kind == Type::Kind::Matrix, "First operand is not a matrix");
    assertmc(GetTypeByResultId(vector_id).kind == Type::Kind::Vector, "Second operand is not a vector");

    const std::shared_ptr<VectorV>& vector = std::get<std::shared_ptr<VectorV>>(GetValue(vector_id));
    const std::shared_ptr<MatrixV>& matrix = std::get<std::shared_ptr<MatrixV>>(GetValue(matrix_id));

    assertmc((vector->elems.size() == matrix->cols.size()),
             "number of components in Vector mismatch number of columns in Matrix");

    std::vector<double> tmp_result;
    tmp_result.resize(type.vector.elem_count, 0.0);

    for (uint32_t col_index = 0; col_index < matrix->cols.size(); ++col_index)
    {
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(matrix->cols[col_index]),
                "Non-vector column value found in matrix operand");
        assertmc(std::holds_alternative<double>(vector->elems[col_index]),
                "Non-floating point value found in vector operand");

        const std::shared_ptr<VectorV>& col_vector = std::get<std::shared_ptr<VectorV>>(matrix->cols[col_index]);
        assertmc(col_vector->elems.size() == type.vector.elem_count,
                "Column type of Matrix mismatch result type");

        double vec_val = std::get<double>(vector->elems[col_index]);

        for (uint32_t row_index = 0; row_index < type.vector.elem_count; ++row_index)
        {
            assertmc(std::holds_alternative<double>(col_vector->elems[row_index]),
                    "Non-floating point value found in column vector operand");

            tmp_result[row_index] += std::get<double>(col_vector->elems[row_index]) * vec_val;
        }
    }

    std::shared_ptr<VectorV> result = std::make_shared<VectorV>();
    for (double result_val : tmp_result)
    {
        result->elems.push_back(result_val);
    }

    SetValue(result_id, result);

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_VectorShuffle(const Instruction& instruction)
{
    /*
    OpVectorShuffle

    Select arbitrary components from two vectors to make a new vector.

    Result Type must be an OpTypeVector.
    The number of components in Result Type must be the same as the number of Component operands.

    Vector 1 and Vector 2 must both have vector types, with the same Component Type as Result Type.
    They do not have to have the same number of components as Result Type or with each other. They are logically
    concatenated, forming a single vector with Vector 1’s components appearing before Vector 2’s. The components of this
    logical vector are logically numbered with a single consecutive set of numbers from 0 to N - 1, where N is the total
    number of components.

    Components are these logical numbers (see above), selecting which of the logically numbered components form the
    result. Each component is an unsigned 32-bit integer. They can select the components in any order and can repeat
    components. The first component of the result is selected by the first Component operand, the second component of
    the result is selected by the second Component operand, etc. A Component literal may also be FFFFFFFF, which means
    the corresponding result component has no source and is undefined. All Component literals must either be FFFFFFFF or
    in [0, N - 1] (inclusive).

    Note: A vector “swizzle” can be done by using the vector for both Vector operands, or
    using an OpUndef for one of the Vector operands.
    */
    assert(instruction.opcode == spv::Op::OpVectorShuffle);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t vec1_id   = instruction.words[3];
    uint32_t vec2_id   = instruction.words[4];

    const Type& type = GetTypeByTypeId(type_id);

    assertmc(type.kind == Type::Kind::Vector, "Non-vector result type");

    const Value& vector1_val = GetValue(vec1_id);
    const Value& vector2_val = GetValue(vec2_id);

    assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(vector1_val),
            "Non-vector value in vector operand 1");
    assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(vector2_val),
            "Non-vector value in vector operand 2");

    const std::shared_ptr<VectorV>& vector1 = std::get<std::shared_ptr<VectorV>>(vector1_val);
    const std::shared_ptr<VectorV>& vector2 = std::get<std::shared_ptr<VectorV>>(vector2_val);

    std::vector<Value> values;
    values.insert(values.end(), vector1->elems.begin(), vector1->elems.end());
    values.insert(values.end(), vector2->elems.begin(), vector2->elems.end());

    std::shared_ptr<VectorV> result = std::make_shared<VectorV>();
    for (uint32_t literal_index = 5; literal_index < instruction.word_count; ++literal_index)
    {
        uint32_t component_index = instruction.words[literal_index];
        if (component_index == 0xFFFFFFFFu)
        {
            Value undef_val = (uint64_t)0xFFFFFFFF;
            result->elems.push_back(undef_val);
            continue;
        }

        assertmc(component_index < values.size(), "Literal index OOB");
        result->elems.push_back(values[component_index]);
    }

    SetValue(result_id, result);

    TryBuildVectorShuffleComponentRanges(result_id, vec1_id, vec2_id, instruction);
    BuildVectorShuffleInvocationDependence(result_id, vec1_id, vec2_id, instruction);
    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_ShiftRightLogical(const Instruction& instruction)
{
    /*
    OpShiftRightLogical

    Shift the bits in Base right by the number of bits specified in Shift.The most-significant bits are zero filled.

    Result Type must be a scalar or vector of integer type.

    The type of each Base and Shift must be a scalar or vector of integer type. Base and Shift must have the same number
    of components. The number of components and bit width of the type of Base must be the same as in Result Type.

    Shift is consumed as an unsigned integer. The resulting value is undefined if Shift is greater than or equal to the
    bit width of the components of Base.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpShiftRightLogical);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t op1_id    = instruction.words[3];
    uint32_t op2_id    = instruction.words[4];

    const Type&  type = GetTypeByTypeId(type_id);
    const Value& op1  = GetValue(op1_id);
    const Value& op2  = GetValue(op2_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        auto vec1 = std::get<std::shared_ptr<VectorV>>(op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(op2);

        assertmc(vec1->elems.size() == vec2->elems.size() && vec1->elems.size() == type.vector.elem_count,
                "Vector size mismatch in Op_ShiftRightLogical");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            if (std::holds_alternative<uint64_t>(vec1->elems[i]) && std::holds_alternative<uint64_t>(vec2->elems[i]))
            {
                result_vec->elems.push_back(std::get<uint64_t>(vec1->elems[i]) >> std::get<uint64_t>(vec2->elems[i]));
            }
            else if (std::holds_alternative<uint64_t>(vec1->elems[i]) &&
                     std::holds_alternative<int64_t>(vec2->elems[i]))
            {
                result_vec->elems.push_back(std::get<uint64_t>(vec1->elems[i]) >> std::get<int64_t>(vec2->elems[i]));
            }
            else if (std::holds_alternative<int64_t>(vec1->elems[i]) &&
                     std::holds_alternative<uint64_t>(vec2->elems[i]))
            {
                result_vec->elems.push_back((uint64_t)std::get<int64_t>(vec1->elems[i]) >>
                                            std::get<uint64_t>(vec2->elems[i]));
            }
            else if (std::holds_alternative<int64_t>(vec1->elems[i]) && std::holds_alternative<int64_t>(vec2->elems[i]))
            {
                result_vec->elems.push_back(std::get<int64_t>(vec1->elems[i]) >> std::get<int64_t>(vec2->elems[i]));
            }
            else
            {
                assertxc("Invalid operand types in Op_ShiftRightLogical vector");
            }
        }
        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Int)
    {
        Value result;
        if (std::holds_alternative<uint64_t>(op1) && std::holds_alternative<uint64_t>(op2))
        {
            result = std::get<uint64_t>(op1) >> std::get<uint64_t>(op2);
        }
        else if (std::holds_alternative<uint64_t>(op1) && std::holds_alternative<int64_t>(op2))
        {
            result = (uint64_t)std::get<uint64_t>(op1) >> std::get<int64_t>(op2);
        }
        else if (std::holds_alternative<int64_t>(op1) && std::holds_alternative<uint64_t>(op2))
        {
            result = (uint64_t)std::get<int64_t>(op1) >> std::get<uint64_t>(op2);
        }
        else if (std::holds_alternative<int64_t>(op1) && std::holds_alternative<int64_t>(op2))
        {
            result = (uint64_t)std::get<int64_t>(op1) >> std::get<int64_t>(op2);
        }
        else
        {
            assertxc("Invalid operand types in Op_ShiftRightLogical");
        }
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type in Op_ShiftRightLogical, must be vector or int");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_ShiftLeftLogical(const Instruction& instruction)
{
    /*
     OpShiftLeftLogical

     Shift the bits in Base left by the number of bits specified in Shift. The most-significant bits are zero filled.
     Result Type must be a scalar or vector of integer type.
     The type of each Base and Shift must be a scalar or vector of integer type. Base and Shift must have the same
     number of components. The number of components and bit width of the type of Base must be the same as in Result
     Type. Shift is consumed as an unsigned integer. The resulting value is undefined if Shift is greater than or equal
     to the bit width of the components of Base. Results are computed per component.
     */
    assert(instruction.opcode == spv::Op::OpShiftLeftLogical);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t op1_id    = instruction.words[3];
    uint32_t op2_id    = instruction.words[4];

    const Type&  type = GetTypeByTypeId(type_id);
    const Value& op1  = GetValue(op1_id);
    const Value& op2  = GetValue(op2_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        auto vec1 = std::get<std::shared_ptr<VectorV>>(op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(op2);

        assertmc(vec1->elems.size() == vec2->elems.size() && vec1->elems.size() == type.vector.elem_count,
                "Vector size mismatch in Op_ShiftLeftLogical");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            if (std::holds_alternative<uint64_t>(vec1->elems[i]) && std::holds_alternative<uint64_t>(vec2->elems[i]))
            {
                result_vec->elems.push_back(std::get<uint64_t>(vec1->elems[i]) << std::get<uint64_t>(vec2->elems[i]));
            }
            else if (std::holds_alternative<int64_t>(vec1->elems[i]) &&
                     std::holds_alternative<uint64_t>(vec2->elems[i]))
            {
                result_vec->elems.push_back(std::get<int64_t>(vec1->elems[i])
                                            << std::get<uint64_t>(vec2->elems[i]));
            }
            else if (std::holds_alternative<uint64_t>(vec1->elems[i]) &&
                     std::holds_alternative<int64_t>(vec2->elems[i]))
            {
                result_vec->elems.push_back((uint64_t)std::get<uint64_t>(vec1->elems[i])
                                            << static_cast<uint64_t>(std::get<int64_t>(vec2->elems[i])));
            }
            else if (std::holds_alternative<int64_t>(vec1->elems[i]) && std::holds_alternative<int64_t>(vec2->elems[i]))
            {
                result_vec->elems.push_back(std::get<int64_t>(vec1->elems[i])
                                            << static_cast<uint64_t>(std::get<int64_t>(vec2->elems[i])));
            }
            else
            {
                assertxc("Invalid operand types in Op_ShiftLeftLogical vector");
            }
        }
        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Int)
    {
        Value result;
        if (std::holds_alternative<uint64_t>(op1) && std::holds_alternative<uint64_t>(op2))
        {
            result = std::get<uint64_t>(op1) << std::get<uint64_t>(op2);
        }
        else if (std::holds_alternative<int64_t>(op1) && std::holds_alternative<uint64_t>(op2))
        {
            result = std::get<int64_t>(op1) << std::get<uint64_t>(op2);
        }

        else if (std::holds_alternative<uint64_t>(op1) && std::holds_alternative<int64_t>(op2))
        {
            result = (uint64_t)std::get<uint64_t>(op1) << static_cast<uint64_t>(std::get<int64_t>(op2));
        }
        else if (std::holds_alternative<int64_t>(op1) && std::holds_alternative<int64_t>(op2))
        {
            result = std::get<int64_t>(op1) << static_cast<uint64_t>(std::get<int64_t>(op2));
        }
        else
        {
            assertxc("Invalid operand types in Op_ShiftLeftLogical");
        }
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type in Op_ShiftLeftLogical, must be vector or int");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_BitwiseOr(const Instruction& instruction)
{
    /*
    OpBitwiseOr

    Result is 1 if either Operand 1 or Operand 2 is 1. Result is 0 if both Operand 1 and Operand 2 are 0.

    Results are computed per component, and within each component, per bit.

    Result Type must be a scalar or vector of integer type.
    The type of Operand 1 and Operand 2 must be a scalar or vector of integer type.
    They must have the same number of components as Result Type.
    They must have the same component width as Result Type.
    */
    assert(instruction.opcode == spv::Op::OpBitwiseOr);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t op1_id    = instruction.words[3];
    uint32_t op2_id    = instruction.words[4];

    const Type&  type    = GetTypeByTypeId(type_id);
    const Value& val_op1 = GetValue(op1_id);
    const Value& val_op2 = GetValue(op2_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands set to be vector type, but they are not, illegal input parameters");

        const Type& elem_type = GetTypeByTypeId(type.vector.elem_type_id);

        assertmc(elem_type.kind == Type::Kind::Int, "Vector element type is not int in OpBitwiseOr");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length");
        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            uint64_t val1;
            if (std::holds_alternative<int64_t>(vec1->elems[i]))
            {
                val1 = bit_cast<uint64_t>(std::get<int64_t>(vec1->elems[i]));
            }
            else
            {
                val1 = std::get<uint64_t>(vec1->elems[i]);
            }

            uint64_t val2;
            if (std::holds_alternative<int64_t>(vec2->elems[i]))
            {
                val2 = bit_cast<uint64_t>(std::get<int64_t>(vec2->elems[i]));
            }
            else
            {
                val2 = std::get<uint64_t>(vec2->elems[i]);
            }

            Value elem_result;
            if (elem_type.scalar.is_signed)
            {
                elem_result = (int64_t)(val1 | val2);
            }
            else
            {
                elem_result = (uint64_t)(val1 | val2);
            }
            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Int)
    {
        uint64_t val1;
        if (std::holds_alternative<int64_t>(val_op1))
        {
            val1 = bit_cast<uint64_t>(std::get<int64_t>(val_op1));
        }
        else
        {
            val1 = std::get<uint64_t>(val_op1);
        }

        uint64_t val2;
        if (std::holds_alternative<int64_t>(val_op2))
        {
            val2 = bit_cast<uint64_t>(std::get<int64_t>(val_op2));
        }
        else
        {
            val2 = std::get<uint64_t>(val_op2);
        }

        Value result;
        if (type.scalar.is_signed)
        {
            result = (int64_t)(val1 | val2);
        }
        else
        {
            result = (uint64_t)(val1 | val2);
        }
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or int");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
    PropagateElementwiseBinaryInvocationDependence(result_id, op1_id, op2_id);
}

void SPIRVSimulator::Op_BitwiseAnd(const Instruction& instruction)
{
    /*
    OpBitwiseAnd

    Result is 1 if both Operand 1 and Operand 2 are 1. Result is 0 if either Operand 1 or Operand 2 are 0.

    Results are computed per component, and within each component, per bit.

    Result Type must be a scalar or vector of integer type.

    The type of Operand 1 and Operand 2 must be a scalar or vector of integer type.
    They must have the same number of components as Result Type. They must have the same component width as Result Type.
    */
    assert(instruction.opcode == spv::Op::OpBitwiseAnd);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t op1_id    = instruction.words[3];
    uint32_t op2_id    = instruction.words[4];

    const Type&  type    = GetTypeByTypeId(type_id);
    const Value& val_op1 = GetValue(op1_id);
    const Value& val_op2 = GetValue(op2_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands set to be vector type, but they are not, illegal input parameters");

        const Type& elem_type = GetTypeByTypeId(type.vector.elem_type_id);

        assertmc(elem_type.kind == Type::Kind::Int, "Vector element type is not int in OpBitwiseAnd");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length");
        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            uint64_t val1;
            if (std::holds_alternative<int64_t>(vec1->elems[i]))
            {
                val1 = bit_cast<uint64_t>(std::get<int64_t>(vec1->elems[i]));
            }
            else if (std::holds_alternative<uint64_t>(vec1->elems[i]))
            {
                val1 = std::get<uint64_t>(vec1->elems[i]);
            }
            else
            {
                assertxc("Invalid vector element type encountered in Op_BitwiseAnd operands");
            }

            uint64_t val2;
            if (std::holds_alternative<int64_t>(vec2->elems[i]))
            {
                val2 = bit_cast<uint64_t>(std::get<int64_t>(vec2->elems[i]));
            }
            else if (std::holds_alternative<uint64_t>(vec2->elems[i]))
            {
                val2 = std::get<uint64_t>(vec2->elems[i]);
            }
            else
            {
                assertxc("Invalid vector element type encountered in Op_BitwiseAnd operands");
            }

            Value elem_result;
            if (elem_type.scalar.is_signed)
            {
                elem_result = (int64_t)(val1 & val2);
            }
            else
            {
                elem_result = (uint64_t)(val1 & val2);
            }

            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Int)
    {
        uint64_t val1;
        if (std::holds_alternative<int64_t>(val_op1))
        {
            val1 = bit_cast<uint64_t>(std::get<int64_t>(val_op1));
        }
        else if (std::holds_alternative<uint64_t>(val_op1))
        {
            val1 = std::get<uint64_t>(val_op1);
        }
        else
        {
            assertxc("Invalid type encountered in Op_BitwiseAnd operands");
        }

        uint64_t val2;
        if (std::holds_alternative<int64_t>(val_op2))
        {
            val2 = bit_cast<uint64_t>(std::get<int64_t>(val_op2));
        }
        else if (std::holds_alternative<uint64_t>(val_op2))
        {
            val2 = std::get<uint64_t>(val_op2);
        }
        else
        {
            assertxc("Invalid type encountered in Op_BitwiseAnd operands");
        }

        Value result;
        if (type.scalar.is_signed)
        {
            result = (int64_t)(val1 & val2);
        }
        else
        {
            result = (uint64_t)(val1 & val2);
        }
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or int");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
    PropagateElementwiseBinaryInvocationDependence(result_id, op1_id, op2_id);
}

void SPIRVSimulator::Op_Not(const Instruction& instruction)
{
    /*
    OpNot

    Complement the bits of Operand.

    Results are computed per component, and within each component, per bit.

    Result Type must be a scalar or vector of integer type.

    Operand's type must be a scalar or vector of integer type.
    It must have the same number of components as Result Type.
    The component width must equal the component width in Result Type.
    */
    assert(instruction.opcode == spv::Op::OpNot);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t op_id     = instruction.words[3];

    const Type&  type    = GetTypeByTypeId(type_id);
    const Value& op_val  = GetValue(op_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(op_val),
                "Operand set to be vector type, but it is not, illegal input parameters");

        const Type& elem_type = GetTypeByTypeId(type.vector.elem_type_id);
        assertmc(elem_type.kind == Type::Kind::Int, "Vector element type is not Int in OpNot");

        auto vec = std::get<std::shared_ptr<VectorV>>(op_val);
        assertmc(vec->elems.size() == type.vector.elem_count,
                "Operands are vector type but not of equal length");

        for (uint32_t i = 0; i < type.vector.elem_count; i++)
        {
            uint64_t val;
            if (std::holds_alternative<int64_t>(vec->elems[i]))
            {
                val = bit_cast<uint64_t>(std::get<int64_t>(vec->elems[i]));
            }
            else if (std::holds_alternative<uint64_t>(vec->elems[i]))
            {
                val = std::get<uint64_t>(vec->elems[i]);
            }
            else
            {
                assertxc("Invalid vector element type encountered in OpNot operands");
            }

            Value elem_result;
            if (elem_type.scalar.is_signed)
            {
                elem_result = (int64_t)(~val);
            }
            else
            {
                elem_result = (uint64_t)(~val);
            }

            result_vec->elems.push_back(elem_result);
        }
        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Int)
    {
        uint64_t val;
        if (std::holds_alternative<int64_t>(op_val))
        {
            val = bit_cast<uint64_t>(std::get<int64_t>(op_val));
        }
        else if (std::holds_alternative<uint64_t>(op_val))
        {
            val = std::get<uint64_t>(op_val);
        }
        else
        {
            assertxc("Invalid type encountered in OpNot operands");
        }

        Value result;
        if (type.scalar.is_signed)
        {
            result = (int64_t)(~val);
        }
        else
        {
            result = (uint64_t)(~val);
        }
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type in OpNot, must be vector or int");
    }

    TransferFlags(result_id, instruction.words[3]);
}

void SPIRVSimulator::Op_All(const Instruction& instruction)
{
    /*
    OpAll

    Result is true if all components of Vector are true, otherwise result is false.

    Result Type must be a Boolean type scalar.

    Vector must be a vector of Boolean type.
    */
    assert(instruction.opcode == spv::Op::OpAll);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t vector_id = instruction.words[3];

    const Type&  type         = GetTypeByTypeId(type_id);
    const Type&  operand_type = GetTypeByResultId(vector_id);
    const Value& vector_val   = GetValue(vector_id);

    assertmc(operand_type.kind == Type::Kind::Vector, "Operand is not of vector type");
    assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(vector_val),
            "Operand is of vector type but does not hold a vector");

    const std::shared_ptr<VectorV>& vec = std::get<std::shared_ptr<VectorV>>(vector_val);

    bool result_bool = true;
    for (const auto& bool_val : vec->elems)
    {
        result_bool = result_bool && (bool)std::get<uint64_t>(bool_val);
    }

    Value result = (uint64_t)result_bool;
    SetValue(result_id, result);

    TransferFlags(result_id, instruction.words[3]);
}

void SPIRVSimulator::Op_Any(const Instruction& instruction)
{
    /*
    OpAny

    Result is true if any component of Vector is true, otherwise result is false.

    Result Type must be a Boolean type scalar.

    Vector must be a vector of Boolean type.
    */
    assert(instruction.opcode == spv::Op::OpAny);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t vector_id = instruction.words[3];

    const Type&  type         = GetTypeByTypeId(type_id);
    const Type&  operand_type = GetTypeByResultId(vector_id);
    const Value& vector_val   = GetValue(vector_id);

    assertmc(operand_type.kind == Type::Kind::Vector, "Operand is not of vector type");
    assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(vector_val),
            "Operand is of vector type but does not hold a vector");

    const std::shared_ptr<VectorV>& vec = std::get<std::shared_ptr<VectorV>>(vector_val);

    bool result_bool = false;
    for (const auto& bool_val : vec->elems)
    {
        result_bool = result_bool || (bool)std::get<uint64_t>(bool_val);
    }

    Value result = (uint64_t)result_bool;
    SetValue(result_id, result);

    TransferFlags(result_id, instruction.words[3]);
}

void SPIRVSimulator::Op_BitCount(const Instruction& instruction)
{
    /*
    OpBitCount

    Count the number of set bits in an object.

    Results are computed per component.

    Result Type must be a scalar or vector of integer type.
    The components must be wide enough to hold the unsigned Width of Base as an unsigned value.
    That is, no sign bit is needed or counted when checking for a wide enough result width.

    Base must be a scalar or vector of integer type. It must have the same number of components as Result Type.

    The result is the unsigned value that is the number of bits in Base that are 1.
    */
    assert(instruction.opcode == spv::Op::OpBitCount);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t base_id   = instruction.words[3];

    const Type&  type     = GetTypeByTypeId(type_id);
    const Value& base_val = GetValue(base_id);

    uint32_t base_type_id = GetTypeID(base_id);

    bool is_arbitrary = ValueIsArbitrary(instruction.words[3]);
    if (type.kind == Type::Kind::Vector)
    {
        const Type&                    base_type = GetTypeByTypeId(base_type_id);
        const std::shared_ptr<VectorV> vec       = std::get<std::shared_ptr<VectorV>>(base_val);

        std::shared_ptr<VectorV> result_vec = std::make_shared<VectorV>();

        bool ab_val = false;
        for (const Value& val : vec->elems)
        {
            result_vec->elems.push_back((uint64_t)CountSetBits(val, base_type.vector.elem_type_id, &ab_val));
        }

        is_arbitrary |= ab_val;

        SetValue(result_id, result_vec);
    }
    else if (type.kind == Type::Kind::Int)
    {
        bool ab_val = false;
        SetValue(result_id, (uint64_t)CountSetBits(base_val, base_type_id, &ab_val));
        is_arbitrary |= ab_val;
    }
    else
    {
        assertxc("Invalid result value, must be vector or int");
    }

    TransferFlags(result_id, instruction.words[3]);

    // This must be done because the presence of any pointers in the target object will make bitcount arbitrary
    if (is_arbitrary)
    {
        SetIsArbitrary(result_id);
    }
}

void SPIRVSimulator::Op_Kill(const Instruction& instruction)
{
    /*
    OpKill

    Deprecated (use OpTerminateInvocation or OpDemoteToHelperInvocation).

    Fragment-shader discard.
    Ceases all further processing in any invocation that executes it: Only instructions these invocations
    executed before OpKill have observable side effects.
    If this instruction is executed in non-uniform control flow, all subsequent control flow is non-uniform
    (for invocations that continue to execute).

    This instruction must be the last instruction in a block.

    This instruction is only valid in the Fragment Execution Model.
    */
    assert(instruction.opcode == spv::Op::OpKill);

    if (verbose_)
    {
        std::cout << execIndent << "Thread killed by OpKill, ceasing all further processing" << std::endl;
    }

    call_stack_.clear();
}

void SPIRVSimulator::Op_TerminateInvocation(const Instruction& instruction)
{
    /*
    OpTerminateInvocation

    Terminate the current fragment shader invocation. Only instructions executed before this instruction have
    observable side effects.
    */
    assert(instruction.opcode == spv::Op::OpTerminateInvocation);

    if (verbose_)
    {
        std::cout << execIndent << "Thread terminated by OpTerminateInvocation, ceasing all further processing"
                  << std::endl;
    }

    call_stack_.clear();
}

void SPIRVSimulator::Op_Unreachable(const Instruction& instruction)
{
    /*
    OpUnreachable

    Behavior is undefined if this instruction is executed.

    This instruction must be the last instruction in a block.
    */
    assert(instruction.opcode == spv::Op::OpUnreachable);

    assertxc("OpUnreachable executed, this is undefined behaviour");
}

void SPIRVSimulator::Op_Undef(const Instruction& instruction)
{
    /*
    OpUndef

    Make an intermediate object whose value is undefined.

    Result Type is the type of object to make. Result Type can be any type except OpTypeVoid.

    Each consumption of Result <id> yields an arbitrary, possibly different bit pattern or abstract value
    resulting in possibly different concrete, abstract, or opaque values.
    */
    assert(instruction.opcode == spv::Op::OpUndef);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];

    SetValue(result_id, MakeDefault(type_id));
}

void SPIRVSimulator::Op_VectorTimesMatrix(const Instruction& instruction)
{
    /*
    OpVectorTimesMatrix

    Linear-algebraic Vector X Matrix.

    Result Type must be a vector of floating-point type.

    Vector must be a vector with the same Component Type as the Component Type in Result Type.
    Its number of components must equal the number of components in each column in Matrix.

    Matrix must be a matrix with the same Component Type as the Component Type in Result Type.

    Its number of columns must equal the number of components in Result Type.
    */
    assert(instruction.opcode == spv::Op::OpVectorTimesMatrix);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t vector_id = instruction.words[3];
    uint32_t matrix_id = instruction.words[4];

    const Type& type = GetTypeByTypeId(type_id);
    assertmc(type.kind == Type::Kind::Vector, "Result operand is not a vector");
    assertmc(GetTypeByResultId(matrix_id).kind == Type::Kind::Matrix, "Second operand is not a matrix");
    assertmc(GetTypeByResultId(vector_id).kind == Type::Kind::Vector, "First operand is not a vector");

    const std::shared_ptr<VectorV>& vector = std::get<std::shared_ptr<VectorV>>(GetValue(vector_id));
    const std::shared_ptr<MatrixV>& matrix = std::get<std::shared_ptr<MatrixV>>(GetValue(matrix_id));

    assertmc((matrix->cols.size() == type.vector.elem_count),
             "number of columns mismatch number of components in result.");

    std::vector<double> tmp_result;
    tmp_result.resize(type.vector.elem_count, 0.0);

    for (uint32_t col_index = 0; col_index < matrix->cols.size(); ++col_index)
    {
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(matrix->cols[col_index]),
                "Non-vector column value found in matrix operand");

        const std::shared_ptr<VectorV>& col_vector = std::get<std::shared_ptr<VectorV>>(matrix->cols[col_index]);

        assertmc((vector->elems.size() == col_vector->elems.size()),
                 "vector size mismatch between Vector and each column in Matrix.");

        for (uint32_t row_index = 0; row_index < col_vector->elems.size(); ++row_index)
        //for (uint32_t row_index = 0; row_index < type.vector.elem_count; ++row_index)
        {
            assertmc(std::holds_alternative<double>(vector->elems[row_index]),
                    "Non-floating point value found in vector operand");

            assertmc(std::holds_alternative<double>(col_vector->elems[row_index]),
                    "Non-floating point value found in column vector operand");

            tmp_result[col_index] +=
                std::get<double>(col_vector->elems[row_index]) * std::get<double>(vector->elems[row_index]);
        }
    }

    std::shared_ptr<VectorV> result = std::make_shared<VectorV>();
    for (double result_val : tmp_result)
    {
        result->elems.push_back(result_val);
    }

    SetValue(result_id, result);

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_ULessThanEqual(const Instruction& instruction)
{
    /*
    OpULessThanEqual

    Unsigned-integer comparison if Operand 1 is less than or equal to Operand 2.

    Result Type must be a scalar or vector of Boolean type.

    The type of Operand 1 and Operand 2 must be a scalar or vector of integer type.
    They must have the same component width, and they must have the same number of components as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpULessThanEqual);

    uint32_t type_id     = instruction.words[1];
    uint32_t result_id   = instruction.words[2];
    uint32_t operand1_id = instruction.words[3];
    uint32_t operand2_id = instruction.words[4];

    Type         type    = GetTypeByTypeId(type_id);
    const Value& val_op1 = GetValue(operand1_id);
    const Value& val_op2 = GetValue(operand2_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands set to be vector type, but they are not, illegal input parameters");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<uint64_t>(vec1->elems[i]) &&
                        std::holds_alternative<uint64_t>(vec2->elems[i]),
                    "Found non-unsigned int operand in vector operands");

            Value elem_result = (uint64_t)(std::get<uint64_t>(vec1->elems[i]) <= std::get<uint64_t>(vec2->elems[i]));
            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        Value result = (uint64_t)(std::get<uint64_t>(val_op1) <= std::get<uint64_t>(val_op2));
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or bool");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_SLessThanEqual(const Instruction& instruction)
{
    /*
    OpSLessThanEqual

    Signed-integer comparison if Operand 1 is less than or equal to Operand 2.

    Result Type must be a scalar or vector of Boolean type.

    The type of Operand 1 and Operand 2 must be a scalar or vector of integer type.
    They must have the same component width, and they must have the same number of components as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpSLessThanEqual);

    uint32_t type_id     = instruction.words[1];
    uint32_t result_id   = instruction.words[2];
    uint32_t operand1_id = instruction.words[3];
    uint32_t operand2_id = instruction.words[4];

    Type         type    = GetTypeByTypeId(type_id);
    const Value& val_op1 = GetValue(operand1_id);
    const Value& val_op2 = GetValue(operand2_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands set to be vector type, but they are not, illegal input parameters");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<int64_t>(vec1->elems[i]) && std::holds_alternative<int64_t>(vec2->elems[i]),
                    "Found non-signed int operand in vector operands");

            Value elem_result = (uint64_t)(std::get<int64_t>(vec1->elems[i]) <= std::get<int64_t>(vec2->elems[i]));
            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        Value result = (uint64_t)(std::get<int64_t>(val_op1) <= std::get<int64_t>(val_op2));
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or bool");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_SGreaterThanEqual(const Instruction& instruction)
{
    /*
    OpSGreaterThanEqual

    Signed-integer comparison if Operand 1 is greater than or equal to Operand 2.

    Result Type must be a scalar or vector of Boolean type.

    The type of Operand 1 and Operand 2 must be a scalar or vector of integer type.
    They must have the same component width, and they must have the same number of components as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpSGreaterThanEqual);

    uint32_t type_id     = instruction.words[1];
    uint32_t result_id   = instruction.words[2];
    uint32_t operand1_id = instruction.words[3];
    uint32_t operand2_id = instruction.words[4];

    Type         type    = GetTypeByTypeId(type_id);
    const Value& val_op1 = GetValue(operand1_id);
    const Value& val_op2 = GetValue(operand2_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands set to be vector type, but they are not, illegal input parameters");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<int64_t>(vec1->elems[i]) && std::holds_alternative<int64_t>(vec2->elems[i]),
                    "Found non-signed int operand in vector operands");

            Value elem_result = (uint64_t)(std::get<int64_t>(vec1->elems[i]) >= std::get<int64_t>(vec2->elems[i]));
            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        Value result = (uint64_t)(std::get<int64_t>(val_op1) >= std::get<int64_t>(val_op2));
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or bool");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_SGreaterThan(const Instruction& instruction)
{
    /*
    OpSGreaterThan

    Signed-integer comparison if Operand 1 is greater than Operand 2.

    Result Type must be a scalar or vector of Boolean type.

    The type of Operand 1 and Operand 2 must be a scalar or vector of integer type.
    They must have the same component width, and they must have the same number of components as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpSGreaterThan);

    uint32_t type_id     = instruction.words[1];
    uint32_t result_id   = instruction.words[2];
    uint32_t operand1_id = instruction.words[3];
    uint32_t operand2_id = instruction.words[4];

    Type         type    = GetTypeByTypeId(type_id);
    const Value& val_op1 = GetValue(operand1_id);
    const Value& val_op2 = GetValue(operand2_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands set to be vector type, but they are not, illegal input parameters");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<int64_t>(vec1->elems[i]) && std::holds_alternative<int64_t>(vec2->elems[i]),
                    "Found non-signed int operand in vector operands");

            Value elem_result = (uint64_t)(std::get<int64_t>(vec1->elems[i]) > std::get<int64_t>(vec2->elems[i]));
            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        Value result = (uint64_t)(std::get<int64_t>(val_op1) > std::get<int64_t>(val_op2));
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or bool");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_SDiv(const Instruction& instruction)
{
    /*
    OpSDiv

    Signed-integer division of Operand 1 divided by Operand 2.

    Result Type must be a scalar, vector of integer type or cooperative matrix.

    The type of Operand 1 and Operand 2 must be a scalar or vector of integer type.
    They must have the same number of components as Result Type. They must have the same component width as Result Type.

    Results are computed per component. Behavior is undefined if Operand 2 is 0.
    Behavior is undefined if Operand 2 is -1 and Operand 1 is the minimum representable value for the operands' type,
    causing signed overflow.
    */
    assert(instruction.opcode == spv::Op::OpSDiv);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];

    Type         type    = GetTypeByTypeId(type_id);
    const Value& val_op1 = GetValue(instruction.words[3]);
    const Value& val_op2 = GetValue(instruction.words[4]);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands set to be vector type, but they are not, illegal input parameters");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            Value elem_result;
	    int64_t op1;
            if (std::holds_alternative<int64_t>(vec1->elems[i]))
            {
                op1 = std::get<int64_t>(vec1->elems[i]);
            }
            else if (std::holds_alternative<uint64_t>(vec1->elems[i]))
            {
                op1 = bit_cast<int64_t>(std::get<uint64_t>(vec1->elems[i]));
            }
            else
            {
                assertxc("Invalid vector element type encountered in Op_SDiv operands");
            }

            int64_t op2 = 0;
            if (std::holds_alternative<int64_t>(vec2->elems[i]))
            {
                op2 = std::get<int64_t>(vec2->elems[i]);
            }
            else if (std::holds_alternative<uint64_t>(vec2->elems[i]))
            {
                op2 = bit_cast<int64_t>(std::get<uint64_t>(vec2->elems[i]));
            }
            else
            {
                assertxc("Invalid vector element type encountered in Op_SDiv operands");
            }

            if (op2 == 0)
            {
                if (verbose_)
                {
                    std::cout << "Divisor in Op_SDiv is 0, this is undefined behaviour, setting to 1"
                              << std::endl;
                }

                op2 = 1;
            }
	    else if (op2 == -1 && op1 == INT64_MIN)
	    {
		if (verbose_)
		{
                    std::cout << "Divisor in Op_SDiv is -1 and Dividend is INT64_MIN,"
			      << "this is undefined behaviour, setting to 1"
                              << std::endl;
		}
		op1 -= 1;
	    }

            elem_result = op1 / op2;

            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Int)
    {
        int64_t op1;
        if (std::holds_alternative<int64_t>(val_op1))
        {
                op1 = std::get<int64_t>(val_op1);
        }
            else if (std::holds_alternative<uint64_t>(val_op1))
        {
                op1 = bit_cast<int64_t>(std::get<uint64_t>(val_op1));
        }
        else
        {
                assertxc("Invalid vector element type encountered in Op_SDiv operands");
        }

        int64_t op2 = 0;
        if (std::holds_alternative<int64_t>(val_op2))
        {
                op2 = std::get<int64_t>(val_op2);
        }
            else if (std::holds_alternative<uint64_t>(val_op2))
        {
                op2 = bit_cast<int64_t>(std::get<uint64_t>(val_op2));
        }
        else
        {
                assertxc("Invalid vector element type encountered in Op_SDiv operands");
        }

        if (op2 == 0)
        {
            if (verbose_)
            {
                std::cout << "Divisor in Op_SDiv is 0, this is undefined behaviour, setting to 1"
                          << std::endl;
            }

            op2 = 1;
        }
        else if (op2 == -1 && op1 == INT64_MIN)
        {
            if (verbose_)
            {
                std::cout << "Divisor in Op_SDiv is -1 and Dividend is INT64_MIN,"
            	      << "this is undefined behaviour, setting to 1"
                          << std::endl;
            }
            op1 -= 1;
        }

        Value result = op1 / op2;

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::CooperativeMatrixKHR)
    {
        uint32_t op1_id = instruction.words[3];
        uint32_t op2_id = instruction.words[4];

        const Type& op1_type = GetTypeByResultId(op1_id);
        const Type& op2_type = GetTypeByResultId(op2_id);
        const Type& result_type = GetTypeByResultId(result_id);

        assertmc(op1_type.kind == Type::Kind::CooperativeMatrixKHR,
                "Op1 must be Cooperative Matrix");
        assertmc(op2_type.kind == Type::Kind::CooperativeMatrixKHR,
                "Op2 must be Cooperative Matrix");
        assertmc(GetTypeByTypeId(op1_type.coopMatrix.component_type_id).kind ==
                GetTypeByTypeId(op2_type.coopMatrix.component_type_id).kind,
                "matrix component type must be same for both operands");

        const Value& op1_val = GetValue(op1_id);
        const Value& op2_val = GetValue(op2_id);

        assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(op1_val),
                "what? op1 is coopMatrix, but does not contain MatrixV");
        assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(op2_val),
                "what? op2 is coopMatrix, but does not contain MatrixV");
        std::shared_ptr<MatrixV> op1_matrix = std::get<std::shared_ptr<MatrixV>>(op1_val);
        std::shared_ptr<MatrixV> op2_matrix = std::get<std::shared_ptr<MatrixV>>(op2_val);
        auto bin_op_div = [](const Value& lhs, const Value& rhs) -> Value{
            if (std::holds_alternative<uint64_t>(lhs) && std::holds_alternative<uint64_t>(rhs))
            {
                int64_t rh = bit_cast<int64_t>(std::get<uint64_t>(rhs));
                if (rh == 0){
                    rh = 1;
                }
                return (bit_cast<int64_t>(std::get<uint64_t>(lhs)) / rh);
            }
            else if (std::holds_alternative<uint64_t>(lhs) && std::holds_alternative<int64_t>(rhs))
            {
                int64_t lh = bit_cast<int64_t>(std::get<uint64_t>(lhs));
                int64_t rh = std::get<int64_t>(rhs);
                if (rh == 0){
                    rh = 1;
                }
                else if (rh == -1 && lh == INT64_MIN)
                {
                    lh -= 1;
                }
                return (lh / rh);
            }
            if (std::holds_alternative<int64_t>(lhs) && std::holds_alternative<uint64_t>(rhs))
            {
                int64_t rh = bit_cast<int64_t>(std::get<uint64_t>(rhs));
                if (rh == 0){
                    rh = 1;
                }
                return (std::get<int64_t>(lhs) / rh);
            }
            else if (std::holds_alternative<int64_t>(lhs) && std::holds_alternative<int64_t>(rhs))
            {
                int64_t lh = std::get<int64_t>(lhs);
                int64_t rh = std::get<int64_t>(rhs);
                if (rh == 0){
                    rh = 1;
                }
                else if (rh == -1 && lh == INT64_MIN)
                {
                    lh -= 1;
                }
                return (lh / rh);
            }
            else
            {
                assertx("Could not find valid parameter type combination for Op_SDiv");
            }
        };
        std::shared_ptr<MatrixV> result = MatrixElementWiseOp(op1_matrix, op2_matrix, bin_op_div);
        assertmc(result != nullptr, "OpIMul: matrices not the same size");
        SetValue(result_id, result);

    }
    else
    {
        assertxc("Invalid result type, must be vector or signed int");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_SNegate(const Instruction& instruction)
{
    /*

    OpSNegate

    Signed-integer subtract of Operand from zero.

    Result Type must be a scalar or vector of integer type.

    Operand’s type must be a scalar or vector of integer type.
    It must have the same number of components as Result Type.
    The component width must equal the component width in Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpSNegate);

    uint32_t type_id    = instruction.words[1];
    uint32_t result_id  = instruction.words[2];
    uint32_t operand_id = instruction.words[3];

    const Type&  type   = GetTypeByTypeId(type_id);
    const Value& val_op = GetValue(operand_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        // TODO: Operands dont have to be signed? If so, fix it
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op),
                "Operand not of vector type");

        auto vec = std::get<std::shared_ptr<VectorV>>(val_op);

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            int64_t elem_result = 0 - std::get<int64_t>(vec->elems[i]);
            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Int)
    {
        // TODO: Operands dont have to be signed? If so, fix it
        assertmc(std::holds_alternative<int64_t>(val_op), "Operands not of int type");

        Value result = 0 - std::get<int64_t>(val_op);

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::CooperativeMatrixKHR)
    {
        Type component_type = GetTypeByTypeId(type.coopMatrix.component_type_id);
        assertmc(component_type.scalar.is_signed, "Matrix elements must be signed");

        assertmc(std::holds_alternative<std::shared_ptr<MatrixV>>(val_op),
                "Operand not a CooperativeMatrix type");
        std::shared_ptr<MatrixV> mat = std::get<std::shared_ptr<MatrixV>>(val_op);

        uint64_t col_count = std::get<uint64_t>(GetValue(type.coopMatrix.col_count_id));
        uint64_t row_count = std::get<uint64_t>(GetValue(type.coopMatrix.row_count_id));

        Value result = std::make_shared<MatrixV>();
        std::shared_ptr<MatrixV> result_mat = std::get<std::shared_ptr<MatrixV>>(result);
        result_mat->cols.reserve(col_count);

        for (uint32_t col = 0; col < col_count; ++col)
        {
            // get the column
            std::shared_ptr<VectorV> column = std::get<std::shared_ptr<VectorV>>(mat->cols[col]);
            std::shared_ptr<VectorV> result_col = std::make_shared<VectorV>();
            //  iterate through column
            for (uint32_t row = 0; row < row_count; ++row)
            {
                int64_t result_elem = 0 - std::get<int64_t>(column->elems[row]);
                result_col->elems.push_back(Value(result_elem));
            }
            result_mat->cols.push_back(result_col);
        }

        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be cooperative matrix, vector or integer");
    }

    TransferFlags(result_id, instruction.words[3]);
}

void SPIRVSimulator::Op_LogicalEqual(const Instruction& instruction)
{
    /*
    OpLogicalEqual

    Result is true if Operand 1 and Operand 2 have the same value.
    Result is false if Operand 1 and Operand 2 have different values.

    Result Type must be a scalar or vector of Boolean type.

    The type of Operand 1 must be the same as Result Type.
    The type of Operand 2 must be the same as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpLogicalEqual);

    uint32_t type_id     = instruction.words[1];
    uint32_t result_id   = instruction.words[2];
    uint32_t operand1_id = instruction.words[3];
    uint32_t operand2_id = instruction.words[4];

    const Type&  type     = GetTypeByTypeId(type_id);
    const Value& operand1 = GetValue(operand1_id);
    const Value& operand2 = GetValue(operand2_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand1),
                "Non-vector value for operand 1 in OpLogicalEqual when using vector type");
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand2),
                "Non-vector value for operand 2 in OpLogicalEqual when using vector type");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(operand1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(operand2);

        assertmc(std::holds_alternative<uint64_t>(vec1->elems[0]),
                "Non-bool value in vector component for operand 1 in OpLogicalEqual");
        assertmc(std::holds_alternative<uint64_t>(vec2->elems[0]),
                "Non-bool value in vector component for operand 2 in OpLogicalEqual");
        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                 "elem length mismatch in OpLogicalEqual");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            result_vec->elems.push_back(
                (uint64_t)(std::get<uint64_t>(vec1->elems[i]) == std::get<uint64_t>(vec2->elems[i])));
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        assertmc(std::holds_alternative<uint64_t>(operand1),
                "Non-bool value for operand 1 in OpLogicalEqual when using bool type");
        assertmc(std::holds_alternative<uint64_t>(operand2),
                "Non-bool value for operand 2 in OpLogicalEqual when using bool type");
        Value result = (uint64_t)(std::get<uint64_t>(operand1) == std::get<uint64_t>(operand2));

        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type for OpLogicalEqual, must be vector or bool");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_LogicalNotEqual(const Instruction& instruction)
{
    /*
    OpLogicalNotEqual

    Result is true if Operand 1 and Operand 2 have different values.
    Result is false if Operand 1 and Operand 2 have the same value.

    Result Type must be a scalar or vector of Boolean type.

    The type of Operand 1 must be the same as Result Type.
    The type of Operand 2 must be the same as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpLogicalNotEqual);

    uint32_t type_id     = instruction.words[1];
    uint32_t result_id   = instruction.words[2];
    uint32_t operand1_id = instruction.words[3];
    uint32_t operand2_id = instruction.words[4];

    const Type&  type     = GetTypeByTypeId(type_id);
    const Value& operand1 = GetValue(operand1_id);
    const Value& operand2 = GetValue(operand2_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand1),
                "Non-vector value for operand 1 in OpLogicalNotEqual when using vector type");
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand2),
                "Non-vector value for operand 2 in OpLogicalNotEqual when using vector type");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(operand1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(operand2);

        assertmc(std::holds_alternative<uint64_t>(vec1->elems[0]),
                "Non-bool value in vector component for operand 1 in OpLogicalNotEqual");
        assertmc(std::holds_alternative<uint64_t>(vec2->elems[0]),
                "Non-bool value in vector component for operand 2 in OpLogicalNotEqual");
        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                 "elem length mismatch in OpLogicalNotEqual");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            result_vec->elems.push_back(
                (uint64_t)(std::get<uint64_t>(vec1->elems[i]) != std::get<uint64_t>(vec2->elems[i])));
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        assertmc(std::holds_alternative<uint64_t>(operand1),
                "Non-bool value for operand 1 in OpLogicalNotEqual when using bool type");
        assertmc(std::holds_alternative<uint64_t>(operand2),
                "Non-bool value for operand 2 in OpLogicalNotEqual when using bool type");
        Value result = (uint64_t)(std::get<uint64_t>(operand1) != std::get<uint64_t>(operand2));

        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type for OpLogicalNotEqual, must be vector or bool");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_LogicalOr(const Instruction& instruction)
{
    /*
    OpLogicalOr

    Result is true if either Operand 1 or Operand 2 is true. Result is false if both Operand 1 and Operand 2 are false.
    Result Type must be a scalar or vector of Boolean type.
    The type of Operand 1 must be the same as Result Type.
    The type of Operand 2 must be the same as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpLogicalOr);

    uint32_t type_id     = instruction.words[1];
    uint32_t result_id   = instruction.words[2];
    uint32_t operand1_id = instruction.words[3];
    uint32_t operand2_id = instruction.words[4];

    const Type&  type     = GetTypeByTypeId(type_id);
    const Value& operand1 = GetValue(operand1_id);
    const Value& operand2 = GetValue(operand2_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand1),
                "Invalid value type for operand 1, must be vector when using vector type");
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand2),
                "Invalid value type for operand 2, must be vector when using vector type");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(operand1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(operand2);

        assertmc(std::holds_alternative<uint64_t>(vec1->elems[0]),
                "Invalid vector component value for operand 1, must be bool");
        assertmc(std::holds_alternative<uint64_t>(vec2->elems[0]),
                "Invalid vector component value for operand 2, must be bool");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            result_vec->elems.push_back(
                (uint64_t)(std::get<uint64_t>(vec1->elems[i]) || std::get<uint64_t>(vec2->elems[i])));
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        assertmc(std::holds_alternative<uint64_t>(operand1),
                "Invalid value for operand 1, must be bool");
        assertmc(std::holds_alternative<uint64_t>(operand2),
                "Invalid value for operand 2, must be bool");
        Value result = (uint64_t)(std::get<uint64_t>(operand1) || std::get<uint64_t>(operand2));

        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or bool");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_LogicalAnd(const Instruction& instruction)
{
    /*
    OpLogicalAnd

    Result is true if both Operand 1 and Operand 2 are true. Result is false if either Operand 1 or Operand 2 are false.
    Result Type must be a scalar or vector of Boolean type.
    The type of Operand 1 must be the same as Result Type.
    The type of Operand 2 must be the same as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpLogicalAnd);

    uint32_t type_id     = instruction.words[1];
    uint32_t result_id   = instruction.words[2];
    uint32_t operand1_id = instruction.words[3];
    uint32_t operand2_id = instruction.words[4];

    const Type&  type     = GetTypeByTypeId(type_id);
    const Value& operand1 = GetValue(operand1_id);
    const Value& operand2 = GetValue(operand2_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand1),
                "Invalid value type for operand 1, must be vector when using vector type");
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand2),
                "Invalid value type for operand 2, must be vector when using vector type");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(operand1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(operand2);

        assertmc(std::holds_alternative<uint64_t>(vec1->elems[0]),
                "Invalid vector component value for operand 1, must be bool");
        assertmc(std::holds_alternative<uint64_t>(vec2->elems[0]),
                "Invalid vector component value for operand 2, must be bool");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            result_vec->elems.push_back(
                (uint64_t)(std::get<uint64_t>(vec1->elems[i]) && std::get<uint64_t>(vec2->elems[i])));
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        assertmc(std::holds_alternative<uint64_t>(operand1),
                "Invalid value for operand 1, must be bool");
        assertmc(std::holds_alternative<uint64_t>(operand2),
                "Invalid value for operand 2, must be bool");
        Value result = (uint64_t)(std::get<uint64_t>(operand1) && std::get<uint64_t>(operand2));

        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or bool");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_MatrixTimesMatrix(const Instruction& instruction)
{
    /*
    OpMatrixTimesMatrix

    Linear-algebraic multiply of LeftMatrix X RightMatrix.
    Result Type must be an OpTypeMatrix whose Column Type is a vector of floating-point type.
    LeftMatrix must be a matrix whose Column Type is the same as the Column Type in Result Type.
    RightMatrix must be a matrix with the same Component Type as the Component Type in Result Type.
    Its number of columns must equal the number of columns in Result Type.
    Its columns must have the same number of components as the number of columns in LeftMatrix.
    */
    assert(instruction.opcode == spv::Op::OpMatrixTimesMatrix);

    uint32_t type_id         = instruction.words[1];
    uint32_t result_id       = instruction.words[2];
    uint32_t matrix_left_id  = instruction.words[3];
    uint32_t matrix_right_id = instruction.words[4];

    const Type& type       = GetTypeByTypeId(type_id);
    const Type& left_type  = GetTypeByResultId(matrix_left_id);
    const Type& right_type = GetTypeByResultId(matrix_right_id);

    assertmc(type.kind == Type::Kind::Matrix, "Result operand is not a matrix");
    assertmc(left_type.kind == Type::Kind::Matrix, "First operand is not a matrix");
    assertmc(right_type.kind == Type::Kind::Matrix, "Second operand is not a matrix");

    const Type& left_col_type = GetTypeByTypeId(left_type.matrix.col_type_id);
    assertmc(left_col_type.kind == Type::Kind::Vector, "Left matrix col type is not vector");

    const std::shared_ptr<MatrixV>& matrix_left  = std::get<std::shared_ptr<MatrixV>>(GetValue(matrix_left_id));
    const std::shared_ptr<MatrixV>& matrix_right = std::get<std::shared_ptr<MatrixV>>(GetValue(matrix_right_id));

    assertmc(type.matrix.col_count == matrix_right->cols.size(),
            "Second operand matrix number of columns dont match the result type");

    std::shared_ptr<MatrixV> result_matrix = std::make_shared<MatrixV>();

    for (uint32_t right_col_index = 0; right_col_index < matrix_right->cols.size(); ++right_col_index)
    {
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(matrix_right->cols[right_col_index]),
                "Non-vector column value found in RightMatrix");

        const auto& right_col_vec = std::get<std::shared_ptr<VectorV>>(matrix_right->cols[right_col_index]);

        assertmc((right_col_vec->elems.size() == matrix_left->cols.size()),
                 "number of components in column in RightMatrix mismatch number of columns in LeftMatrix");

        std::vector<double> tmp_result;
        tmp_result.resize(left_col_type.vector.elem_count, 0.0);

        for (uint32_t left_col_index = 0; left_col_index < matrix_left->cols.size(); ++left_col_index)
        {
            assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(matrix_left->cols[left_col_index]),
                    "Non-vector column value found in LeftMatrix operand");
            assertmc(std::holds_alternative<double>(right_col_vec->elems[left_col_index]),
                    "Non-floating point value found in column vector in RightMatrix operand");

            const std::shared_ptr<VectorV>& left_col_vector =
                std::get<std::shared_ptr<VectorV>>(matrix_left->cols[left_col_index]);

            double val = std::get<double>(right_col_vec->elems[left_col_index]);

            assertmc((left_col_vector->elems.size() == left_col_type.vector.elem_count),
                     "column type is not the same between LeftMatrix and result type");

            for (uint32_t row_index = 0; row_index < left_col_vector->elems.size(); ++row_index)
            {
                assertmc(std::holds_alternative<double>(left_col_vector->elems[row_index]),
                        "Non-floating point value found in column vector in LeftMatrix operand");
                tmp_result[row_index] += std::get<double>(left_col_vector->elems[row_index]) * val;
            }
        }

        std::shared_ptr<VectorV> new_column = std::make_shared<VectorV>();
        for (auto col_val : tmp_result)
        {
            new_column->elems.push_back(col_val);
        }
        result_matrix->cols.push_back(new_column);
    }

    SetValue(result_id, result_matrix);

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_IsNan(const Instruction& instruction)
{
    /*
    OpIsNan

    Result is true if x is a NaN for the floating-point encoding used by the type of x, otherwise result is false.

    Result Type must be a scalar or vector of Boolean type.

    x must be a scalar or vector of floating-point type. It must have the same number of components as Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpIsNan);

    /*
    Floats are guaranteed to be nan under the following conditions GPU side:

        Case                   Guaranteed NaN on GPU?        Notes
           0.0 / 0.0              ✅                            Division by zero with zero numerator
           sqrt(x < 0)            ✅                            May be clamped under fast math (only in strict mode)
           log(x <= 0)            ✅                            log(0) = -Inf; log(x < 0) = NaN
           asin(x > 1 or < -1)    ✅                            Domain violation
           acos(x > 1 or < -1)    ✅                            Domain violation
           Arithmetic on NaN      ✅                            Follows IEEE NaN propagation

    For other cases, the results are not guaranteed and we can do whatever we want.

    Still this stuff is chaotic due to the large amount of slack compilers have here,
    results can be undefined or take multiple values in practice for many operations so always print a
    warning when we encounter this instruction.

    Also, C++ math functions can do a lot of wild stuff here, but apart from the operands above there are no guarantees
    GPU side either so we should be good.

    NOTE: We should investigate this carefully and in depth if we ever see broken behaviour in applications that use
    OpIsNan.
    */
    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t x_id      = instruction.words[3];

    const Type&  type  = GetTypeByTypeId(type_id);
    const Value& x_val = GetValue(x_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(x_val),
                "Invalid value type for operand 1, must be vector when using vector type");

        auto x_vec = std::get<std::shared_ptr<VectorV>>(x_val);

        assertmc(std::holds_alternative<double>(x_vec->elems[0]),
                "Invalid vector component value for operand 1, must be bool");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            result_vec->elems.push_back((uint64_t)(std::isnan(std::get<double>(x_vec->elems[i]))));
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        assertmc(std::holds_alternative<double>(x_val), "Invalid value for operand 1, must be bool");
        Value result = (uint64_t)(std::isnan(std::get<double>(x_val)));

        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or bool");
    }

    TransferFlags(result_id, instruction.words[3]);
}

void SPIRVSimulator::Op_IsInf(const Instruction& instruction)
{
    /*
    OpIsInf

    Result is true if x is an infinity for the floating-point encoding used by the type of x, otherwise result is false.

    WARNING: Implementation may be broken
    */
    assert(instruction.opcode == spv::Op::OpIsInf);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t x_id      = instruction.words[3];

    const Type&  type  = GetTypeByTypeId(type_id);
    const Value& x_val = GetValue(x_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(x_val),
                "Invalid value type for operand 1, must be vector when using vector type");

        auto x_vec = std::get<std::shared_ptr<VectorV>>(x_val);

        assertmc(std::holds_alternative<double>(x_vec->elems[0]),
                "Invalid vector component value for operand 1, must be float");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            result_vec->elems.push_back((uint64_t)(std::isinf(std::get<double>(x_vec->elems[i]))));
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::BoolT)
    {
        assertmc(std::holds_alternative<double>(x_val), "Invalid value for operand 1, must be float");
        Value result = (uint64_t)(std::isinf(std::get<double>(x_val)));

        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or bool");
    }

    TransferFlags(result_id, instruction.words[3]);
}

void SPIRVSimulator::Op_SampledImage(const Instruction& instruction)
{
    /*
    OpSampledImage

    Create a sampled image, containing both a sampler and an image.

    Result Type must be OpTypeSampledImage.

    Image is an object whose type is an OpTypeImage, whose Sampled operand is
    0 or 1, and whose Dim operand is not SubpassData. Additionally, starting with
    version 1.6, the Dim operand must not be Buffer.

    Sampler must be an object whose type is OpTypeSampler.

    If the client API does not ignore Depth, the Image Type operand of the Result
    Type must be the same as the type of Image. Otherwise, the type of Image and
    the Image Type operand of the Result Type must be two OpTypeImage with all
    operands matching each other except for Depth which can be different.
    */
    assert(instruction.opcode == spv::Op::OpSampledImage);

    uint32_t result_type_id = instruction.words[1];
    uint32_t result_id      = instruction.words[2];
    uint32_t image_id       = instruction.words[3];
    uint32_t sampler_id     = instruction.words[4];

    SampledImageV new_si{ std::get<uint64_t>(GetValue(image_id)), std::get<uint64_t>(GetValue(sampler_id)) };
    SetValue(result_id, new_si);
}

void SPIRVSimulator::Op_ImageSampleDrefImplicitLod(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpImageSampleDrefImplicitLod);

    uint32_t type_id          = instruction.words[1];
    uint32_t result_id        = instruction.words[2];
    uint32_t sampled_image_id = instruction.words[3];
    uint32_t coordinate_id    = instruction.words[4];
    uint32_t dref_id          = instruction.words[5];

    uint32_t image_operand_mask = 0;
    if (instruction.word_count > 6)
    {
        image_operand_mask = instruction.words[6];
    }

    SetValue(result_id, MakeDefault(type_id));
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_ImageSampleImplicitLod(const Instruction& instruction)
{
    /*
    OpImageSampleImplicitLod

    Sample an image with an implicit level of detail.

    An invocation will not execute a dynamic instance of this instruction (X') until all invocations in its
    derivative group have executed all dynamic instances that are program-ordered before X'.

    Result Type must be a vector of four components of floating-point type or integer type. Its
    components must be the same as Sampled Type of the underlying OpTypeImage (unless that
    underlying Sampled Type is OpTypeVoid).

    Sampled Image must be an object whose type is OpTypeSampledImage. Its OpTypeImage must
    not have a Dim of Buffer. The MS operand of the underlying OpTypeImage must be 0.

    Coordinate must be a scalar or vector of floating-point type. It contains (u[, v] …​ [, array layer]) as
    needed by the definition of Sampled Image. It may be a vector larger than needed, but all unused
    components appear after all used components.

    Image Operands encodes what operands follow, as per Image Operands.

    This instruction is only valid in the Fragment Execution Model. In addition, it consumes an implicit
    derivative that can be affected by code motion.
    */
    assert(instruction.opcode == spv::Op::OpImageSampleImplicitLod);

    uint32_t type_id          = instruction.words[1];
    uint32_t result_id        = instruction.words[2];
    uint32_t sampled_image_id = instruction.words[3];
    uint32_t coordinate_id    = instruction.words[4];

    uint32_t image_operand_mask = 0;
    if (instruction.word_count > 5)
    {
        image_operand_mask = instruction.words[5];
    }

    SetValue(result_id, MakeDefault(type_id));
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_ImageSampleExplicitLod(const Instruction& instruction)
{
    /*
    OpImageSampleExplicitLod

    Sample an image using an explicit level of detail.

    Result Type must be a vector of four components of floating-point type or integer type. Its components
    must be the same as Sampled Type of the underlying OpTypeImage (unless that underlying Sampled
    Type is OpTypeVoid).

    Sampled Image must be an object whose type is OpTypeSampledImage. Its OpTypeImage must not
    have a Dim of Buffer. The MS operand of the underlying OpTypeImage must be 0.

    Coordinate must be a scalar or vector of floating-point type or integer type. It contains (u[, v] …​ [, array
    layer]) as needed by the definition of Sampled Image. Unless the Kernel capability is declared, it must
    be floating point. It may be a vector larger than needed, but all unused components appear after all used
    components.

    Image Operands encodes what operands follow, as per Image Operands. Either Lod or Grad image
    operands must be present.
    */
    assert(instruction.opcode == spv::Op::OpImageSampleExplicitLod);

    uint32_t type_id            = instruction.words[1];
    uint32_t result_id          = instruction.words[2];
    uint32_t sampled_image_id   = instruction.words[3];
    uint32_t coordinate_id      = instruction.words[4];
    uint32_t image_operand_mask = instruction.words[5];

    SetValue(result_id, MakeDefault(type_id));
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_ImageSampleDrefExplicitLod(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpImageSampleDrefExplicitLod);

    uint32_t type_id            = instruction.words[1];
    uint32_t result_id          = instruction.words[2];
    uint32_t sampled_image_id   = instruction.words[3];
    uint32_t coordinate_id      = instruction.words[4];
    uint32_t dref_id            = instruction.words[5];
    uint32_t image_operand_mask = instruction.words[6];

    SetValue(result_id, MakeDefault(type_id));
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_ImageFetch(const Instruction& instruction)
{
    /*
    OpImageFetch

    Fetch a single texel from an image whose Sampled operand is 1.

    Result Type must be a vector of four components of floating-point type or integer type.
    Its components must be the same as Sampled Type of the underlying OpTypeImage
    (unless that underlying Sampled Type is OpTypeVoid).

    Image must be an object whose type is OpTypeImage. Its Dim operand must not be Cube, and its Sampled operand must
    be 1.

    Coordinate must be a scalar or vector of integer type. It contains (u[, v] …​ [, array layer]) as needed
    by the definition of Sampled Image.

    Image Operands encodes what operands follow, as per Image Operands.
    */
    assert(instruction.opcode == spv::Op::OpImageFetch);

    uint32_t type_id       = instruction.words[1];
    uint32_t result_id     = instruction.words[2];
    uint32_t image_id      = instruction.words[3];
    uint32_t coordinate_id = instruction.words[4];

    uint32_t image_operand_mask = 0;
    if (instruction.word_count > 5)
    {
        image_operand_mask = instruction.words[5];
    }

    SetValue(result_id, MakeDefault(type_id));
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_ImageGather(const Instruction& instruction)
{
    /*
    OpImageGather

    Gathers the requested component from four texels.

    Result Type must be a vector of four components of floating-point type or integer type. Its components
    must be the same as Sampled Type of the underlying OpTypeImage (unless that underlying Sampled
    Type is OpTypeVoid). It has one component per gathered texel.

    Sampled Image must be an object whose type is OpTypeSampledImage. Its OpTypeImage must have
    a Dim of 2D, Cube, or Rect. The MS operand of the underlying OpTypeImage must be 0.

    Coordinate must be a scalar or vector of floating-point type. It contains (u[, v] …​ [, array layer]) as
    needed by the definition of Sampled Image.

    Component is the component number gathered from all four texels. It must be a 32-bit integer type
    scalar. Behavior is undefined if its value is not 0, 1, 2 or 3.

    Image Operands encodes what operands follow, as per Image Operands.
    */
    assert(instruction.opcode == spv::Op::OpImageGather);

    uint32_t type_id          = instruction.words[1];
    uint32_t result_id        = instruction.words[2];
    uint32_t sampled_image_id = instruction.words[3];
    uint32_t coordinate_id    = instruction.words[4];
    uint32_t component_id     = instruction.words[5];

    uint32_t image_operand_mask = 0;
    if (instruction.word_count > 6)
    {
        image_operand_mask = instruction.words[6];
    }

    SetValue(result_id, MakeDefault(type_id));
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_ImageRead(const Instruction& instruction)
{
    /*
    OpImageRead

    Read a texel from an image without a sampler.

    Result Type must be a scalar or vector of floating-point type or integer type. It must be a scalar or
    vector with component type the same as Sampled Type of the OpTypeImage (unless that Sampled
    Type is OpTypeVoid).

    Image must be an object whose type is OpTypeImage with a Sampled operand of 0 or 2. If the
    Arrayed operand is 1, then additional capabilities may be required; e.g., ImageCubeArray, or
    ImageMSArray.

    Coordinate must be a scalar or vector of floating-point type or integer type. It contains non-normalized
    texel coordinates (u[, v] …​ [, array layer]) as needed by the definition of Image. See the
    client API specification for handling of coordinates outside the image.

    If the Image Dim operand is SubpassData, Coordinate is relative to the current fragment location.
    See the client API specification for more detail on how these coordinates are applied.

    If the Image Dim operand is not SubpassData, the Image Format must not be Unknown, unless
    the StorageImageReadWithoutFormat Capability was declared.

    Image Operands encodes what operands follow, as per Image Operands.
    */
    assert(instruction.opcode == spv::Op::OpImageRead);

    uint32_t result_type_id = instruction.words[1];
    uint32_t result_id      = instruction.words[2];
    uint32_t image_id       = instruction.words[3];
    uint32_t coordinate_id  = instruction.words[4];

    uint32_t image_operand_mask = 0;
    if (instruction.word_count > 5)
    {
        image_operand_mask = instruction.words[5];
    }

    const Type& result_type     = GetTypeByTypeId(result_type_id);
    const Type& image_type      = GetTypeByResultId(image_id);
    const Type& coordinate_type = GetTypeByResultId(coordinate_id);

    const Type& sampled_type = GetTypeByTypeId(image_type.image.sampled_type_id);

    assert(sampled_type.kind == Type::Kind::Void || sampled_type.kind == Type::Kind::Int ||
           sampled_type.kind == Type::Kind::Float);
    SetValue(result_id, MakeDefault(result_type_id));

    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_ImageWrite(const Instruction& instruction)
{
    /*
    OpImageWrite

    Write a texel to an image without a sampler.

    Image must be an object whose type is OpTypeImage with a Sampled operand of 0 or 2. If the
    Arrayed operand is 1, then additional capabilities may be required; e.g., ImageCubeArray, or
    ImageMSArray. Its Dim operand must not be SubpassData.

    Coordinate must be a scalar or vector of floating-point type or integer type. It contains non-normalized
    texel coordinates (u[, v] …​ [, array layer]) as needed by the definition of Image. See
    the client API specification for handling of coordinates outside the image.

    Texel is the data to write. It must be a scalar or vector with component type the same as
    Sampled Type of the OpTypeImage (unless that Sampled Type is OpTypeVoid).

    The Image Format must not be Unknown, unless the StorageImageWriteWithoutFormat
    Capability was declared.

    Image Operands encodes what operands follow, as per Image Operands.
    */
    assert(instruction.opcode == spv::Op::OpImageWrite);

    uint32_t image_id      = instruction.words[1];
    uint32_t coordinate_id = instruction.words[2];
    uint32_t texel_id      = instruction.words[3];

    uint32_t image_operand_mask = 0;
    if (instruction.word_count > 5)
    {
        image_operand_mask = instruction.words[5];
    }
    // Currently a NOP
}

void SPIRVSimulator::Op_ImageQuerySize(const Instruction& instruction)
{
    /*
    OpImageQuerySize

    Query the dimensions of Image, with no level of detail.

    Result Type must be an integer type scalar or vector. The number of components must be:
    1 for the 1D and Buffer dimensionalities,
    2 for the 2D, Cube, and Rect dimensionalities,
    3 for the 3D dimensionality,
    plus 1 more if the image type is arrayed. This vector is filled in with (width [, height] [, elements])
    where elements is the number of layers in an image array or the number of cubes in a cube-map
    array.

    Image must be an object whose type is OpTypeImage. Its Dim operand must be one of those listed
    under Result Type, above. Additionally, if its Dim is 1D, 2D, 3D, or Cube, it must also have either an
    MS of 1 or a Sampled of 0 or 2. There is no implicit level-of-detail consumed by this instruction. See
    OpImageQuerySizeLod for querying images having level of detail. See the client API specification
    for additional image type restrictions.
    */
    assert(instruction.opcode == spv::Op::OpImageQuerySize);

    uint32_t result_type_id = instruction.words[1];
    uint32_t result_id      = instruction.words[2];
    uint32_t image_id       = instruction.words[3];

    const Type& result_type = GetTypeByTypeId(result_type_id);
    const Type& image_type  = GetTypeByResultId(image_id);

    std::vector<uint64_t> size;
    switch (image_type.image.dim)
    {
        case spv::Dim::Dim1D:
        case spv::Dim::DimBuffer:
        {
            if (image_type.image.dim == spv::Dim::Dim1D)
            {
                assert(image_type.image.multisampled == 1 || image_type.image.sampled == 0 ||
                       image_type.image.sampled == 2);
            }

            size.resize(1, 1);

            break;
        }
        case spv::Dim::Dim2D:
        case spv::Dim::DimCube:
        case spv::Dim::DimRect:
        {
            if (image_type.image.dim == spv::Dim::Dim2D || image_type.image.dim == spv::Dim::DimCube)
            {
                assert(image_type.image.multisampled == 1 || image_type.image.sampled == 0 ||
                       image_type.image.sampled == 2);
            }

            size.resize(2, 1);

            break;
        }
        case spv::Dim::Dim3D:
        {
            if (image_type.image.dim == spv::Dim::Dim3D)
            {
                assert(image_type.image.multisampled == 1 || image_type.image.sampled == 0 ||
                       image_type.image.sampled == 2);
            }

            size.resize(3, 1);

            break;
        }
        default:
        {
            assert(false); // These image dimensions are not accepted for this opcode.
        }
    }

    if (image_type.image.arrayed == 1)
    {
        size.push_back(1);
    }

    if (result_type.kind == Type::Kind::Int)
    {
        assert(size.size() == 1);

        if (result_type.scalar.is_signed)
        {
            SetValue(result_id, int64_t(size[0]));
        }
        else
        {
            SetValue(result_id, uint64_t(size[0]));
        }
    }
    else if (result_type.kind == Type::Kind::Vector)
    {
        assert(size.size() == result_type.vector.elem_count);

        const Type& result_elem_type = GetTypeByTypeId(result_type.vector.elem_type_id);
        assert(result_elem_type.kind == Type::Kind::Int);

        std::shared_ptr<VectorV> result_value = std::make_shared<VectorV>();

        result_value->elems.resize(result_type.vector.elem_count);
        for (unsigned i = 0; i < result_type.vector.elem_count; ++i)
        {
            if (result_elem_type.scalar.is_signed)
            {
                result_value->elems[i] = int64_t(size[i]);
            }
            else
            {
                result_value->elems[i] = uint64_t(size[i]);
            }
        }

        SetValue(result_id, result_value);
    }
    else
    {
        assert(false);
    }

    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_ImageQuerySizeLod(const Instruction& instruction)
{
    /*
    OpImageQuerySizeLod

    Query the dimensions of Image for mipmap level for Level of Detail.

    Result Type must be an integer type scalar or vector. The number of components must be
    1 for the 1D dimensionality,
    2 for the 2D and Cube dimensionalities,
    3 for the 3D dimensionality,
    plus 1 more if the image type is arrayed. This vector is filled in with (width [, height] [, depth] [, elements])
    where elements is the number of layers in an image array, or the number of cubes in a cube-map array.

    Image must be an object whose type is OpTypeImage. Its Dim operand must be one of 1D, 2D, 3D, or Cube, and its MS
    must be 0. See OpImageQuerySize for querying image types without level of detail. See the client API specification
    for additional image type restrictions.

    Level of Detail is used to compute which mipmap level to query and must be a 32-bit integer type scalar.
    */
    assert(instruction.opcode == spv::Op::OpImageQuerySizeLod);

    uint32_t result_type_id = instruction.words[1];
    uint32_t result_id      = instruction.words[2];
    uint32_t image_id       = instruction.words[3];
    uint32_t lod            = instruction.words[4];

    const Type& result_type = GetTypeByTypeId(result_type_id);
    const Type& image_type  = GetTypeByResultId(image_id);

    assertmc(image_type.kind == Type::Kind::Image, "Image type is not Image");

    std::vector<uint64_t> size;
    switch (image_type.image.dim)
    {
        case spv::Dim::Dim1D:
        case spv::Dim::DimBuffer:
        {
            size.resize(1, 1);
            break;
        }
        case spv::Dim::Dim2D:
        case spv::Dim::DimCube:
        case spv::Dim::DimRect:
        {
            size.resize(2, 1);
            break;
        }
        case spv::Dim::Dim3D:
        {
            size.resize(3, 1);
            break;
        }
        default:
        {
            assertmc(false, "Invalid image dimensions in Op_ImageQuerySizeLod");
        }
    }

    if (image_type.image.arrayed == 1)
    {
        size.push_back(1);
    }

    if (result_type.kind == Type::Kind::Int)
    {
        assertmc(size.size() == 1, "Calculated dim size does not match scalar return type");

        if (result_type.scalar.is_signed)
        {
            SetValue(result_id, int64_t(size[0]));
        }
        else
        {
            SetValue(result_id, uint64_t(size[0]));
        }
    }
    else if (result_type.kind == Type::Kind::Vector)
    {
        assertmc(size.size() == result_type.vector.elem_count,
                "Calculated dim size does not match return vector type size");

        const Type& result_elem_type = GetTypeByTypeId(result_type.vector.elem_type_id);
        assertmc(result_elem_type.kind == Type::Kind::Int, "Vectory element type must be int");

        std::shared_ptr<VectorV> result_value = std::make_shared<VectorV>();

        result_value->elems.resize(result_type.vector.elem_count);
        for (unsigned i = 0; i < result_type.vector.elem_count; ++i)
        {
            if (result_elem_type.scalar.is_signed)
            {
                result_value->elems[i] = int64_t(size[i]);
            }
            else
            {
                result_value->elems[i] = uint64_t(size[i]);
            }
        }

        SetValue(result_id, result_value);
    }
    else
    {
        assertxc("Invalid result type in Op_ImageQuerySizeLod");
    }

    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_ImageQueryLevels(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpImageQueryLevels);

    uint32_t result_type_id = instruction.words[1];
    uint32_t result_id      = instruction.words[2];
    uint32_t image_id       = instruction.words[3];

    const Type& result_type = GetTypeByTypeId(result_type_id);
    assertmc(result_type.kind == Type::Kind::Int, "Op_ImageQueryLevels result type must be int");

    if (result_type.scalar.is_signed)
    {
        SetValue(result_id, int64_t(1));
    }
    else
    {
        SetValue(result_id, uint64_t(1));
    }

    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_FunctionParameter(const Instruction& instruction)
{
    /*
    OpFunctionParameter

    Declare a formal parameter of the current function.

    Result Type is the type of the parameter.

    This instruction must immediately follow an OpFunction or OpFunctionParameter instruction.
    The order of contiguous OpFunctionParameter instructions is the same order arguments are listed in
    an OpFunctionCall instruction to this function.

    It is also the same order in which Parameter Type operands are listed in the OpTypeFunction of the
    Function Type operand for this function’s OpFunction instruction.
    */
    // This is a nop in our implementation (handled at parse time)
    assert(instruction.opcode == spv::Op::OpFunctionParameter);
}

void SPIRVSimulator::Op_EmitVertex(const Instruction& instruction)
{
    /*
    OpEmitVertex

    Emits the current values of all output variables to the current output primitive.
    After execution, the values of all output variables are undefined.

    This instruction must only be used when only one stream is present.
    */
    assert(instruction.opcode == spv::Op::OpEmitVertex);
    std::cout << "WARNING: Geometry shaders not implemented, instructions are ignored" << std::endl;
}

void SPIRVSimulator::Op_EndPrimitive(const Instruction& instruction)
{
    /*
    OpEndPrimitive

    Finish the current primitive and start a new one. No vertex is emitted.

    This instruction must only be used when only one stream is present.
    */
    assert(instruction.opcode == spv::Op::OpEndPrimitive);
    std::cout << "WARNING: Geometry shaders not implemented, instructions are ignored" << std::endl;
}

void SPIRVSimulator::Op_EmitMeshTasksEXT(const Instruction& instruction)
{
    /*
    OpEmitMeshTasksEXT

    Emit mesh task workgroups and terminate the current task shader invocation group. The simulator executes one
    shader module in isolation, so downstream mesh shader workgroups are not launched here.
    */
    assert(instruction.opcode == spv::Op::OpEmitMeshTasksEXT);

    // Unlike OpReturn, this terminates the entire task shader invocation group. It can be executed from a helper
    // function, so unwinding only the current frame would incorrectly resume execution in its caller.
    call_stack_.clear();
}

void SPIRVSimulator::Op_SetMeshOutputsEXT(const Instruction& instruction)
{
    /*
    OpSetMeshOutputsEXT

    Set the number of vertices and primitives produced by the mesh shader. Output primitive assembly is outside the
    simulator's memory and pointer analysis, so no additional state is needed here.
    */
    assert(instruction.opcode == spv::Op::OpSetMeshOutputsEXT);
}

void SPIRVSimulator::Op_UConvert(const Instruction& instruction)
{
    /*
    OpUConvert

    Convert value numerically from one unsigned integer width to another width.
    */
    assert(instruction.opcode == spv::Op::OpUConvert);

    uint32_t type_id    = instruction.words[1];
    uint32_t result_id  = instruction.words[2];
    uint32_t operand_id = instruction.words[3];

    const Value& operand      = GetValue(operand_id);
    const Type&  type         = GetTypeByTypeId(type_id);
    const Type&  operand_type = GetTypeByResultId(operand_id);

    if (type.kind == Type::Kind::Vector)
    {
        assertmc(operand_type.kind == Type::Kind::Vector,
                "Operand must be vector type in Op_UConvert");
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                "Operand value must be vector in Op_UConvert");

        const Type& result_elem_type  = GetTypeByTypeId(type.vector.elem_type_id);
        const Type& operand_elem_type = GetTypeByTypeId(operand_type.vector.elem_type_id);
        assertmc(result_elem_type.kind == Type::Kind::Int && !result_elem_type.scalar.is_signed,
                "Result elements must be unsigned ints in Op_UConvert");
        assertmc(operand_elem_type.kind == Type::Kind::Int && !operand_elem_type.scalar.is_signed,
                "Operand elements must be unsigned ints in Op_UConvert");
        assertmc(type.vector.elem_count == operand_type.vector.elem_count,
                "Vector sizes must match in Op_UConvert");

        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);
        auto  vec        = std::get<std::shared_ptr<VectorV>>(operand);

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            result_vec->elems.push_back(MaskToWidth(GetIntegerBits(vec->elems[i]), result_elem_type.scalar.width));
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Int)
    {
        assertmc(!type.scalar.is_signed, "Result must be unsigned int in Op_UConvert");
        assertmc(operand_type.kind == Type::Kind::Int && !operand_type.scalar.is_signed,
                "Operand must be unsigned int in Op_UConvert");

        SetValue(result_id, MaskToWidth(GetIntegerBits(operand), type.scalar.width));
    }
    else
    {
        assertxc("Invalid result type in Op_UConvert");
    }

    TransferFlags(result_id, operand_id);
    CopyInvocationDependenceMetadata(result_id, operand_id);
}

void SPIRVSimulator::Op_SConvert(const Instruction& instruction)
{
    /*
    OpSConvert

    Convert value numerically from one signed integer width to another width.
    */
    assert(instruction.opcode == spv::Op::OpSConvert);

    uint32_t type_id    = instruction.words[1];
    uint32_t result_id  = instruction.words[2];
    uint32_t operand_id = instruction.words[3];

    const Value& operand      = GetValue(operand_id);
    const Type&  type         = GetTypeByTypeId(type_id);
    const Type&  operand_type = GetTypeByResultId(operand_id);

    if (type.kind == Type::Kind::Vector)
    {
        assertmc(operand_type.kind == Type::Kind::Vector,
                "Operand must be vector type in Op_SConvert");
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                "Operand value must be vector in Op_SConvert");

        const Type& result_elem_type  = GetTypeByTypeId(type.vector.elem_type_id);
        const Type& operand_elem_type = GetTypeByTypeId(operand_type.vector.elem_type_id);
        assertmc(result_elem_type.kind == Type::Kind::Int && result_elem_type.scalar.is_signed,
                "Result elements must be signed ints in Op_SConvert");
        assertmc(operand_elem_type.kind == Type::Kind::Int && operand_elem_type.scalar.is_signed,
                "Operand elements must be signed ints in Op_SConvert");
        assertmc(type.vector.elem_count == operand_type.vector.elem_count,
                "Vector sizes must match in Op_SConvert");

        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);
        auto  vec        = std::get<std::shared_ptr<VectorV>>(operand);

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            result_vec->elems.push_back(SignExtendToInt64(GetIntegerBits(vec->elems[i]), result_elem_type.scalar.width));
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Int)
    {
        assertmc(type.scalar.is_signed, "Result must be signed int in Op_SConvert");
        assertmc(operand_type.kind == Type::Kind::Int && operand_type.scalar.is_signed,
                "Operand must be signed int in Op_SConvert");

        SetValue(result_id, SignExtendToInt64(GetIntegerBits(operand), type.scalar.width));
    }
    else
    {
        assertxc("Invalid result type in Op_SConvert");
    }

    TransferFlags(result_id, operand_id);
}

void SPIRVSimulator::Op_FConvert(const Instruction& instruction)
{
    /*
    OpFConvert

    Convert value numerically from one floating-point width to another width.

    Result Type must be a scalar or vector of floating-point type.

    Float Value must be a scalar or vector of floating-point type.
    It must have the same number of components as Result Type.
    The component type must not equal the component type in Result Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpFConvert);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t value_id  = instruction.words[3];

    // We always store as doubles, this just equates to a type change
    SetValue(result_id, GetValue(value_id));
    TransferFlags(result_id, value_id);
}

void SPIRVSimulator::Op_Image(const Instruction& instruction)
{
    /*
    OpImage

    Extract the image from a sampled image.

    Result Type must be OpTypeImage.

    Sampled Image must have type OpTypeSampledImage whose Image Type is the same as Result Type.
    */
    assert(instruction.opcode == spv::Op::OpImage);

    uint32_t type_id          = instruction.words[1];
    uint32_t result_id        = instruction.words[2];
    uint32_t sampled_image_id = instruction.words[3];

    Value sampled_image = GetValue(sampled_image_id);
    assertmc(std::holds_alternative<SampledImageV>(sampled_image), "Input value is not a SampledImage");

    uint64_t result_image = (uint64_t)(std::get<SampledImageV>(sampled_image).image_handle);
    SetValue(result_id, result_image);
}

void SPIRVSimulator::Op_ConvertFToS(const Instruction& instruction)
{
    /*

    OpConvertFToS

    Convert value numerically from floating point to signed integer, with round toward 0.0.

    Result Type must be a scalar or vector of integer type. Behavior is undefined if Result Type is not wide enough to
    hold the converted value.

    Float Value must be a scalar or vector of floating-point type. It must have the same number of components as Result
    Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpConvertFToS);

    uint32_t type_id    = instruction.words[1];
    uint32_t result_id  = instruction.words[2];
    uint32_t operand_id = instruction.words[3];

    Value       operand      = GetValue(operand_id);
    const Type& type         = GetTypeByTypeId(type_id);
    const Type& operand_type = GetTypeByResultId(operand_id);

    if (type.kind == Type::Kind::CooperativeMatrixKHR)
    {
        const Type& val_type = GetTypeByResultId(operand_id);
        const Value& val_op = GetValue(operand_id);

        assertmc(val_type.kind == Type::Kind::CooperativeMatrixKHR &&
            std::holds_alternative<std::shared_ptr<MatrixV>>(val_op),
            "Operand set to be matrix type in OpConvertFToS, but it is not, illegal input parameters");
        const Type& comp_type = GetTypeByTypeId(val_type.coopMatrix.component_type_id);
        const Type& result_comp_type = GetTypeByTypeId(type.coopMatrix.component_type_id);
        assertmc(comp_type.kind == Type::Kind::Float,
                "Operand matrix does not contain floats");
        assertmc(result_comp_type.kind == Type::Kind::Int && result_comp_type.scalar.is_signed == true,
                "Result matrix does not contain signed scalars");
        uint64_t val_col_count = std::get<uint64_t>(GetValue(val_type.coopMatrix.col_count_id));
        uint64_t val_row_count = std::get<uint64_t>(GetValue(val_type.coopMatrix.row_count_id));
        assertmc(std::get<uint64_t>(GetValue(type.coopMatrix.col_count_id)) == val_col_count,
                "operand and result matrix size mismatch - columns");
        assertmc(std::get<uint64_t>(GetValue(type.coopMatrix.row_count_id)) == val_row_count,
                "operand and result matrix size mismatch - rows");

        std::shared_ptr<MatrixV> src_mat = std::get<std::shared_ptr<MatrixV>>(val_op);
        std::shared_ptr<MatrixV> result = std::make_shared<MatrixV>();
        result->cols.reserve(val_col_count);
        for ( size_t col = 0; col < val_col_count; ++col)
        {
            std::shared_ptr<VectorV> src_col = std::get<std::shared_ptr<VectorV>>(src_mat->cols[col]);
            std::shared_ptr<VectorV> res_col = std::make_shared<VectorV>();
            res_col->elems.reserve(val_row_count);
            for (size_t row = 0; row < val_row_count; ++row)
            {
                    double element = std::get<double>(src_col->elems[row]);
                    res_col->elems.push_back((int64_t)element);

            }
            result->cols.push_back(res_col);
        }

        SetValue(result_id, result);
    }
    else if (operand_type.kind == Type::Kind::Vector)
    {
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                "Operand is set to be vector type, but it is not, illegal input parameters");

        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        auto vec = std::get<std::shared_ptr<VectorV>>(operand);

        assertmc((vec->elems.size() == type.vector.elem_count),
                "Operand vector length does not match result type");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<double>(vec->elems[i]),
                    "Non-float operand detected in vector operand for Op_ConvertFToS");
            int64_t elem_result = std::trunc(std::get<double>(vec->elems[i]));
            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (operand_type.kind == Type::Kind::Float)
    {
        assertmc(std::holds_alternative<double>(operand),
                "Non-float operand detected in Op_ConvertFToS");

        int64_t result = std::trunc(std::get<double>(operand));
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or float");
    }

    TransferFlags(result_id, operand_id);
}

void SPIRVSimulator::Op_ConvertFToU(const Instruction& instruction)
{
    /*
    OpConvertFToU

    Convert value numerically from floating point to unsigned integer, with round toward 0.0.

    Result Type must be a scalar or vector of integer type, whose Signedness operand is 0.
    Behavior is undefined if Result Type is not wide enough to hold the converted value.

    Float Value must be a scalar or vector of floating-point type. It must have the same number of components as Result
    Type.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpConvertFToU);

    uint32_t type_id    = instruction.words[1];
    uint32_t result_id  = instruction.words[2];
    uint32_t operand_id = instruction.words[3];

    Value       operand      = GetValue(operand_id);
    const Type& type         = GetTypeByTypeId(type_id);
    const Type& operand_type = GetTypeByResultId(operand_id);

    if (type.kind == Type::Kind::CooperativeMatrixKHR)
    {
        const Type& val_type = GetTypeByResultId(operand_id);
        const Value& val_op = GetValue(operand_id);

        assertmc(val_type.kind == Type::Kind::CooperativeMatrixKHR &&
            std::holds_alternative<std::shared_ptr<MatrixV>>(val_op),
            "Operand set to be matrix type in OpConvertFToU, but it is not, illegal input parameters");
        const Type& comp_type = GetTypeByTypeId(val_type.coopMatrix.component_type_id);
        const Type& result_comp_type = GetTypeByTypeId(type.coopMatrix.component_type_id);
        assertmc(comp_type.kind == Type::Kind::Float,
                "Operand matrix does not contain floats");
        assertmc(result_comp_type.kind == Type::Kind::Int && result_comp_type.scalar.is_signed == false,
                "Result matrix does not contain unsigned scalars");
        uint64_t val_col_count = std::get<uint64_t>(GetValue(val_type.coopMatrix.col_count_id));
        uint64_t val_row_count = std::get<uint64_t>(GetValue(val_type.coopMatrix.row_count_id));
        assertmc(std::get<uint64_t>(GetValue(type.coopMatrix.col_count_id)) == val_col_count,
                "operand and result matrix size mismatch - columns");
        assertmc(std::get<uint64_t>(GetValue(type.coopMatrix.row_count_id)) == val_row_count,
                "operand and result matrix size mismatch - rows");

        std::shared_ptr<MatrixV> src_mat = std::get<std::shared_ptr<MatrixV>>(val_op);
        std::shared_ptr<MatrixV> result = std::make_shared<MatrixV>();
        result->cols.reserve(val_col_count);
        for ( size_t col = 0; col < val_col_count; ++col)
        {
            std::shared_ptr<VectorV> src_col = std::get<std::shared_ptr<VectorV>>(src_mat->cols[col]);
            std::shared_ptr<VectorV> res_col = std::make_shared<VectorV>();
            res_col->elems.reserve(val_row_count);
            for (size_t row = 0; row < val_row_count; ++row)
            {
                    double element = std::get<double>(src_col->elems[row]);
                    res_col->elems.push_back((uint64_t)element);

            }
            result->cols.push_back(res_col);
        }

        SetValue(result_id, result);
    }
    else if (operand_type.kind == Type::Kind::Vector)
    {
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                "Operand is set to be vector type, but it is not, illegal input parameters");

        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        auto vec = std::get<std::shared_ptr<VectorV>>(operand);

        assertmc((vec->elems.size() == type.vector.elem_count),
                "Operand vector length does not match result type");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<double>(vec->elems[i]),
                    "Non-float operand detected in vector operand for Op_ConvertFToU");
            int64_t elem_result = std::trunc(std::get<double>(vec->elems[i]));
            elem_result         = elem_result < 0 ? 0 : elem_result;
            result_vec->elems.push_back((uint64_t)elem_result);
        }

        SetValue(result_id, result);
    }
    else if (operand_type.kind == Type::Kind::Float)
    {
        assertmc(std::holds_alternative<double>(operand),
                "Non-float operand detected in Op_ConvertFToU");

        int64_t result = std::trunc(std::get<double>(operand));
        result         = result < 0 ? 0 : result;
        SetValue(result_id, (uint64_t)result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or float");
    }

    TransferFlags(result_id, operand_id);
}

void SPIRVSimulator::Op_FRem(const Instruction& instruction)
{
    /*
    OpFRem

    The floating-point remainder whose sign matches the sign of Operand 1.

    Result Type must be a scalar or vector of floating-point type.

    The types of Operand 1 and Operand 2 both must be the same as Result Type.

    Results are computed per component. The resulting value is undefined if Operand 2 is 0.
    Otherwise, the result is the remainder r of Operand 1 divided by Operand 2 where if r ≠ 0,
    the sign of r is the same as the sign of Operand 1.
    */
    assert(instruction.opcode == spv::Op::OpFRem);

    uint32_t type_id      = instruction.words[1];
    uint32_t result_id    = instruction.words[2];
    uint32_t operand_1_id = instruction.words[3];
    uint32_t operand_2_id = instruction.words[4];

    Value       operand_1 = GetValue(operand_1_id);
    Value       operand_2 = GetValue(operand_2_id);
    const Type& type      = GetTypeByTypeId(type_id);

    if (type.kind == Type::Kind::Vector)
    {
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand_1),
                "First operand is set to be vector type, but it is not, illegal input parameters");
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand_2),
                "Second operand is set to be vector type, but it is not, illegal input parameters");

        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        auto vec1 = std::get<std::shared_ptr<VectorV>>(operand_1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(operand_2);

        assertmc(((vec1->elems.size() == type.vector.elem_count) && (vec1->elems.size() == vec2->elems.size())),
                "Operand vector lengths do not match");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<double>(vec1->elems[i]),
                    "Non-float operand detected in first vector operand for Op_FRem");
            assertmc(std::holds_alternative<double>(vec2->elems[i]),
                    "Non-float operand detected in second vector operand for Op_FRem");

            double val_1 = std::get<double>(vec1->elems[i]);
            double val_2 = std::get<double>(vec2->elems[i]);

            double elem_result = std::fmod(val_1, val_2);

            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Float)
    {
        assertmc(std::holds_alternative<double>(operand_1), "First operand is non-float in Op_FRem");
        assertmc(std::holds_alternative<double>(operand_2), "Second operand is non-float in Op_FRem");

        double val_1 = std::get<double>(operand_1);
        double val_2 = std::get<double>(operand_2);

        double result = std::fmod(val_1, val_2);

        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or float");
    }

    TransferFlags(result_id, operand_1_id);
    TransferFlags(result_id, operand_2_id);
}

void SPIRVSimulator::Op_FMod(const Instruction& instruction)
{
    /*
    OpFMod

    The floating-point remainder whose sign matches the sign of Operand 2.

    Result Type must be a scalar or vector of floating-point type.

    The types of Operand 1 and Operand 2 both must be the same as Result Type.

    Results are computed per component. The resulting value is undefined if Operand 2 is 0.
    Otherwise, the result is the remainder r of Operand 1 divided by Operand 2 where if r ≠ 0,
    the sign of r is the same as the sign of Operand 2.
    */
    assert(instruction.opcode == spv::Op::OpFMod);

    uint32_t type_id      = instruction.words[1];
    uint32_t result_id    = instruction.words[2];
    uint32_t operand_1_id = instruction.words[3];
    uint32_t operand_2_id = instruction.words[4];

    Value       operand_1 = GetValue(operand_1_id);
    Value       operand_2 = GetValue(operand_2_id);
    const Type& type      = GetTypeByTypeId(type_id);

    if (type.kind == Type::Kind::Vector)
    {
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand_1),
                "First operand is set to be vector type, but it is not, illegal input parameters");
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand_2),
                "Second operand is set to be vector type, but it is not, illegal input parameters");

        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        auto vec1 = std::get<std::shared_ptr<VectorV>>(operand_1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(operand_2);

        assertmc(((vec1->elems.size() == type.vector.elem_count) && (vec1->elems.size() == vec2->elems.size())),
                "Operand vector lengths do not match");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<double>(vec1->elems[i]),
                    "Non-float operand detected in first vector operand for Op_FMod");
            assertmc(std::holds_alternative<double>(vec2->elems[i]),
                    "Non-float operand detected in second vector operand for Op_FMod");

            double val_1 = std::get<double>(vec1->elems[i]);
            double val_2 = std::get<double>(vec2->elems[i]);

            double elem_result = std::fmod(val_1, val_2);

            if ((elem_result != 0.0) && (std::signbit(elem_result) != std::signbit(val_2)))
            {
                elem_result += val_2;
            }

            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Float)
    {
        assertmc(std::holds_alternative<double>(operand_1), "First operand is non-float in Op_FMod");
        assertmc(std::holds_alternative<double>(operand_2), "Second operand is non-float in Op_FMod");

        double val_1 = std::get<double>(operand_1);
        double val_2 = std::get<double>(operand_2);

        double result = std::fmod(val_1, val_2);

        if ((result != 0.0) && (std::signbit(result) != std::signbit(val_2)))
        {
            result += val_2;
        }

        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or float");
    }

    TransferFlags(result_id, operand_1_id);
    TransferFlags(result_id, operand_2_id);
}

void SPIRVSimulator::Op_AtomicAnd(const Instruction& instruction)
{
    /*
    OpAtomicAnd

    Atomically write the bitwise AND of the original pointee value and Value, returning the original value.
    */
    assert(instruction.opcode == spv::Op::OpAtomicAnd);

    uint32_t type_id    = instruction.words[1];
    uint32_t result_id  = instruction.words[2];
    uint32_t pointer_id = instruction.words[3];
    uint32_t scope_id   = instruction.words[4];
    uint32_t sem_id     = instruction.words[5];
    uint32_t value_id   = instruction.words[6];

    const Type&  type        = GetTypeByTypeId(type_id);
    const Value& pointer_val = GetValue(pointer_id);
    const Value& value       = GetValue(value_id);

    assertmc(std::holds_alternative<PointerV>(pointer_val),
            "Pointer operand is not a pointer in Op_AtomicAnd");
    assertmc(type.kind == Type::Kind::Int, "Result type is not int in Op_AtomicAnd");

    const PointerV& pointer = std::get<PointerV>(pointer_val);
    const std::optional<Value> pointee_value = ReadPointer(pointer);
    if (!pointee_value)
    {
        return;
    }
    const Value& pointee_val = *pointee_value;

    assertmc(std::holds_alternative<uint64_t>(pointee_val) || std::holds_alternative<int64_t>(pointee_val),
            "Operand type is not int in Op_AtomicAnd");

    Value result;
    if (std::holds_alternative<uint64_t>(pointee_val))
    {
        result = (uint64_t)(std::get<uint64_t>(pointee_val) & std::get<uint64_t>(value));
    }
    else
    {
        result = (int64_t)(std::get<int64_t>(pointee_val) & std::get<int64_t>(value));
    }

    if (!WritePointer(pointer, result))
    {
        return;
    }

    SetValue(result_id, pointee_val);
    TransferFlagsFromPointee(result_id, pointer);
    TransferFlagsToPointee(pointer_id, value_id);
}

void SPIRVSimulator::Op_AtomicOr(const Instruction& instruction)
{
    /*
    OpAtomicOr

    Perform the following steps atomically with respect to any other atomic accesses within Memory to the same location:
    1) load through Pointer to get an Original Value,
    2) get a New Value by the bitwise OR of Original Value and Value, and
    3) store the New Value back through Pointer.

    The instruction’s result is the Original Value.

    Result Type must be an integer type scalar.

    The type of Value must be the same as Result Type. The type of the value pointed to by Pointer must be the same as
    Result Type.

    Memory is a memory Scope.
    */
    assert(instruction.opcode == spv::Op::OpAtomicOr);

    uint32_t type_id    = instruction.words[1];
    uint32_t result_id  = instruction.words[2];
    uint32_t pointer_id = instruction.words[3];
    uint32_t scope_id   = instruction.words[4];
    uint32_t sem_id     = instruction.words[5];
    uint32_t value_id   = instruction.words[6];

    const Type&  type        = GetTypeByTypeId(type_id);
    const Value& pointer_val = GetValue(pointer_id);
    const Value& value       = GetValue(value_id);

    assertmc(std::holds_alternative<PointerV>(pointer_val),
            "Pointer operand is not a pointer in Op_AtomicOr");
    assertmc(type.kind == Type::Kind::Int, "Result type is not int in Op_AtomicOr");

    const PointerV& pointer = std::get<PointerV>(pointer_val);
    const std::optional<Value> pointee_value = ReadPointer(pointer);
    if (!pointee_value)
    {
        return;
    }
    const Value& pointee_val = *pointee_value;

    assertmc(std::holds_alternative<uint64_t>(pointee_val) || std::holds_alternative<int64_t>(pointee_val),
            "Operand type is not int in Op_AtomicOr");

    Value result;
    if (std::holds_alternative<uint64_t>(pointee_val))
    {
        result = (uint64_t)(std::get<uint64_t>(pointee_val) | std::get<uint64_t>(value));
    }
    else
    {
        result = (int64_t)(std::get<int64_t>(pointee_val) | std::get<int64_t>(value));
    }

    if (!WritePointer(pointer, result))
    {
        return;
    }

    SetValue(result_id, pointee_val);
    TransferFlagsFromPointee(result_id, pointer);
    TransferFlagsToPointee(pointer_id, value_id);
}

void SPIRVSimulator::Op_AtomicXor(const Instruction& instruction)
{
    /*
    OpAtomicXor

    Atomically write the bitwise XOR of the original pointee value and Value, returning the original value.
    */
    assert(instruction.opcode == spv::Op::OpAtomicXor);

    uint32_t type_id    = instruction.words[1];
    uint32_t result_id  = instruction.words[2];
    uint32_t pointer_id = instruction.words[3];
    uint32_t scope_id   = instruction.words[4];
    uint32_t sem_id     = instruction.words[5];
    uint32_t value_id   = instruction.words[6];

    const Type&  type        = GetTypeByTypeId(type_id);
    const Value& pointer_val = GetValue(pointer_id);
    const Value& value       = GetValue(value_id);

    assertmc(std::holds_alternative<PointerV>(pointer_val),
            "Pointer operand is not a pointer in Op_AtomicXor");
    assertmc(type.kind == Type::Kind::Int, "Result type is not int in Op_AtomicXor");

    const PointerV& pointer = std::get<PointerV>(pointer_val);
    const std::optional<Value> pointee_value = ReadPointer(pointer);
    if (!pointee_value)
    {
        return;
    }
    const Value& pointee_val = *pointee_value;

    assertmc(std::holds_alternative<uint64_t>(pointee_val) || std::holds_alternative<int64_t>(pointee_val),
            "Operand type is not int in Op_AtomicXor");

    Value result;
    if (std::holds_alternative<uint64_t>(pointee_val))
    {
        result = (uint64_t)(std::get<uint64_t>(pointee_val) ^ std::get<uint64_t>(value));
    }
    else
    {
        result = (int64_t)(std::get<int64_t>(pointee_val) ^ std::get<int64_t>(value));
    }

    if (!WritePointer(pointer, result))
    {
        return;
    }

    SetValue(result_id, pointee_val);
    TransferFlagsFromPointee(result_id, pointer);
    TransferFlagsToPointee(pointer_id, value_id);
}

void SPIRVSimulator::Op_AtomicUMax(const Instruction& instruction)
{
    /*
    OpAtomicUMax

    Perform the following steps atomically with respect to any other atomic accesses within Memory to the same location:
    1) load through Pointer to get an Original Value,
    2) get a New Value by finding the largest unsigned integer of Original Value and Value, and
    3) store the New Value back through Pointer.

    The instruction’s result is the Original Value.

    Result Type must be an integer type scalar.

    The type of Value must be the same as Result Type. The type of the value pointed to by Pointer must be the same as
    Result Type.

    Memory is a memory Scope.
    */
    assert(instruction.opcode == spv::Op::OpAtomicUMax);

    uint32_t type_id    = instruction.words[1];
    uint32_t result_id  = instruction.words[2];
    uint32_t pointer_id = instruction.words[3];
    uint32_t scope_id   = instruction.words[4];
    uint32_t sem_id     = instruction.words[5];
    uint32_t value_id   = instruction.words[6];

    const Type&  type        = GetTypeByTypeId(type_id);
    const Value& pointer_val = GetValue(pointer_id);
    const Value& value       = GetValue(value_id);

    assertmc(std::holds_alternative<PointerV>(pointer_val),
            "Pointer operand is not a pointer in Op_AtomicUMax");
    assertmc(type.kind == Type::Kind::Int, "Result type is not int in Op_AtomicUMax");

    const PointerV& pointer = std::get<PointerV>(pointer_val);
    const std::optional<Value> pointee_value = ReadPointer(pointer);
    if (!pointee_value)
    {
        return;
    }
    const Value& pointee_val = *pointee_value;

    assertmc(std::holds_alternative<uint64_t>(pointee_val) || std::holds_alternative<int64_t>(pointee_val),
            "Operand type is not int in Op_AtomicUMax");

    Value result;
    if (std::holds_alternative<uint64_t>(pointee_val))
    {
        result = (uint64_t)std::max(std::get<uint64_t>(pointee_val), std::get<uint64_t>(value));
    }
    else
    {
        result = (int64_t)std::max(std::get<int64_t>(pointee_val), std::get<int64_t>(value));
    }

    if (!WritePointer(pointer, result))
    {
        return;
    }

    SetValue(result_id, pointee_val);
    TransferFlagsFromPointee(result_id, pointer);
    TransferFlagsToPointee(pointer_id, value_id);
}

void SPIRVSimulator::Op_AtomicSMax(const Instruction& instruction)
{
    /*
    OpAtomicSMax

    Atomically load through Pointer, store the largest signed integer of the original value and Value, and return the
    original value.
    */
    assert(instruction.opcode == spv::Op::OpAtomicSMax);

    uint32_t type_id    = instruction.words[1];
    uint32_t result_id  = instruction.words[2];
    uint32_t pointer_id = instruction.words[3];
    uint32_t value_id   = instruction.words[6];

    const Type&  type        = GetTypeByTypeId(type_id);
    const Value& pointer_val = GetValue(pointer_id);
    const Value& value       = GetValue(value_id);

    assertmc(std::holds_alternative<PointerV>(pointer_val),
            "Pointer operand is not a pointer in Op_AtomicSMax");
    assertmc(type.kind == Type::Kind::Int, "Result type is not int in Op_AtomicSMax");

    const PointerV& pointer = std::get<PointerV>(pointer_val);
    const std::optional<Value> pointee_value = ReadPointer(pointer);
    if (!pointee_value)
    {
        return;
    }
    const Value& pointee_val = *pointee_value;

    assertmc((std::holds_alternative<uint64_t>(pointee_val) || std::holds_alternative<int64_t>(pointee_val)) &&
                (std::holds_alternative<uint64_t>(value) || std::holds_alternative<int64_t>(value)),
            "Operand type is not int in Op_AtomicSMax");

    int64_t signed_pointee = SignExtendToInt64(GetIntegerBits(pointee_val), type.scalar.width);
    int64_t signed_value   = SignExtendToInt64(GetIntegerBits(value), type.scalar.width);
    if (!WritePointer(pointer, signed_pointee < signed_value ? value : pointee_val))
    {
        return;
    }

    SetValue(result_id, pointee_val);
    TransferFlagsFromPointee(result_id, pointer);
    TransferFlagsToPointee(pointer_id, value_id);
}

void SPIRVSimulator::Op_AtomicUMin(const Instruction& instruction)
{
    /*

    OpAtomicUMin

    Perform the following steps atomically with respect to any other atomic accesses within Memory to the same location:
    1) load through Pointer to get an Original Value,
    2) get a New Value by finding the smallest unsigned integer of Original Value and Value, and
    3) store the New Value back through Pointer.

    The instruction’s result is the Original Value.

    Result Type must be an integer type scalar.

    The type of Value must be the same as Result Type. The type of the value pointed to by Pointer must be the same as
    Result Type.

    Memory is a memory Scope.
    */
    assert(instruction.opcode == spv::Op::OpAtomicUMin);

    uint32_t type_id    = instruction.words[1];
    uint32_t result_id  = instruction.words[2];
    uint32_t pointer_id = instruction.words[3];
    // uint32_t scope_id      = instruction.words[4];
    // uint32_t sem_id        = instruction.words[5];
    uint32_t value_id = instruction.words[6];

    const Type&  type        = GetTypeByTypeId(type_id);
    const Value& pointer_val = GetValue(pointer_id);
    const Value& value       = GetValue(value_id);

    assertmc(std::holds_alternative<PointerV>(pointer_val),
            "Pointer operand is not a pointer in Op_AtomicUMin");
    assertmc(type.kind == Type::Kind::Int, "Result type is not int in Op_AtomicUMin");

    const PointerV& pointer = std::get<PointerV>(pointer_val);
    const std::optional<Value> pointee_value = ReadPointer(pointer);
    if (!pointee_value)
    {
        return;
    }
    const Value& pointee_val = *pointee_value;

    assertmc(std::holds_alternative<uint64_t>(pointee_val) || std::holds_alternative<int64_t>(pointee_val),
            "Operand type is not int in Op_AtomicUMin");

    Value result;
    if (std::holds_alternative<uint64_t>(pointee_val))
    {
        result = (uint64_t)std::min(std::get<uint64_t>(pointee_val), std::get<uint64_t>(value));
    }
    else
    {
        result = (int64_t)std::min(std::get<int64_t>(pointee_val), std::get<int64_t>(value));
    }

    if (!WritePointer(pointer, result))
    {
        return;
    }

    SetValue(result_id, pointee_val);
    TransferFlagsFromPointee(result_id, pointer);
    TransferFlagsToPointee(pointer_id, value_id);
}

void SPIRVSimulator::Op_BitReverse(const Instruction& instruction)
{
    /*
    OpBitReverse

    Reverse the bits in an object.

    Results are computed per component.

    Result Type must be a scalar or vector of integer type.

    The type of Base must be the same as Result Type.

    The bit-number n of the result is taken from bit-number Width - 1 - n of Base, where Width is the OpTypeInt operand
    of the Result Type.
    */
    assert(instruction.opcode == spv::Op::OpBitReverse);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t base_id   = instruction.words[3];

    const Type& type = GetTypeByTypeId(type_id);
    assertmc(type.kind == Type::Kind::Int, "Non-integer type in Op_BitReverse result type");

    Value operand = GetValue(base_id);

    if (type.kind == Type::Kind::Vector)
    {
        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(operand),
                "Non-vector type found in Op_BitReverse operand");

        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        const auto& vec = std::get<std::shared_ptr<VectorV>>(operand);

        assertmc((vec->elems.size() == type.vector.elem_count),
                "Operand vector length do not match result type");

        const Type& elem_type = GetTypeByTypeId(type.vector.elem_type_id);

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            assertmc(std::holds_alternative<uint64_t>(vec->elems[i]),
                    "Non-integer type in Op_BitReverse operand");

            uint64_t operand_val;
            if (std::holds_alternative<uint64_t>(vec->elems[i]))
            {
                operand_val = std::get<uint64_t>(vec->elems[i]);
            }
            else
            {
                operand_val = bit_cast<uint64_t>(std::get<int64_t>(vec->elems[i]));
            }

            uint64_t elem_result = ReverseBits(operand_val, type.scalar.width);

            if (elem_type.scalar.is_signed)
            {
                result_vec->elems.push_back(bit_cast<int64_t>(elem_result));
            }
            else
            {
                result_vec->elems.push_back(elem_result);
            }
        }

        SetValue(result_id, result);
    }
    else
    {
        assertmc(std::holds_alternative<uint64_t>(operand) || std::holds_alternative<int64_t>(operand),
                "Non-integer type in Op_BitReverse operand");

        uint64_t operand_val;
        if (std::holds_alternative<uint64_t>(operand))
        {
            operand_val = std::get<uint64_t>(operand);
        }
        else
        {
            operand_val = bit_cast<uint64_t>(std::get<int64_t>(operand));
        }

        uint64_t result = ReverseBits(operand_val, type.scalar.width);

        if (type.scalar.is_signed)
        {
            SetValue(result_id, bit_cast<int64_t>(result));
        }
        else
        {
            SetValue(result_id, result);
        }
    }

    TransferFlags(result_id, base_id);
}

void SPIRVSimulator::Op_BitwiseXor(const Instruction& instruction)
{
    /*
    OpBitwiseXor

    Result is 1 if exactly one of Operand 1 or Operand 2 is 1. Result is 0 if Operand 1 and Operand 2 have the same
    value.

    Results are computed per component, and within each component, per bit.

    Result Type must be a scalar or vector of integer type.
    The type of Operand 1 and Operand 2 must be a scalar or vector of integer type.
    They must have the same number of components as Result Type.
    They must have the same component width as Result Type.
    */
    assert(instruction.opcode == spv::Op::OpBitwiseXor);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t op1_id    = instruction.words[3];
    uint32_t op2_id    = instruction.words[4];

    const Type&  type    = GetTypeByTypeId(type_id);
    const Value& val_op1 = GetValue(op1_id);
    const Value& val_op2 = GetValue(op2_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        assertmc(std::holds_alternative<std::shared_ptr<VectorV>>(val_op1) &&
                    std::holds_alternative<std::shared_ptr<VectorV>>(val_op2),
                "Operands set to be vector type, but they are not, illegal input parameters");

        const Type& elem_type = GetTypeByTypeId(type.vector.elem_type_id);

        assertmc(elem_type.kind == Type::Kind::Int, "Vector element type is not int in Op_BitwiseXor");

        auto vec1 = std::get<std::shared_ptr<VectorV>>(val_op1);
        auto vec2 = std::get<std::shared_ptr<VectorV>>(val_op2);

        assertmc((vec1->elems.size() == vec2->elems.size()) && (vec1->elems.size() == type.vector.elem_count),
                "Operands are vector type but not of equal length");
        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            uint64_t val1;
            if (std::holds_alternative<int64_t>(vec1->elems[i]))
            {
                val1 = bit_cast<uint64_t>(std::get<int64_t>(vec1->elems[i]));
            }
            else
            {
                val1 = std::get<uint64_t>(vec1->elems[i]);
            }

            uint64_t val2;
            if (std::holds_alternative<int64_t>(vec2->elems[i]))
            {
                val2 = bit_cast<uint64_t>(std::get<int64_t>(vec2->elems[i]));
            }
            else
            {
                val2 = std::get<uint64_t>(vec2->elems[i]);
            }

            Value elem_result;
            if (elem_type.scalar.is_signed)
            {
                elem_result = (int64_t)(val1 ^ val2);
            }
            else
            {
                elem_result = (uint64_t)(val1 ^ val2);
            }
            result_vec->elems.push_back(elem_result);
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Int)
    {
        uint64_t val1;
        if (std::holds_alternative<int64_t>(val_op1))
        {
            val1 = bit_cast<uint64_t>(std::get<int64_t>(val_op1));
        }
        else
        {
            val1 = std::get<uint64_t>(val_op1);
        }

        uint64_t val2;
        if (std::holds_alternative<int64_t>(val_op2))
        {
            val2 = bit_cast<uint64_t>(std::get<int64_t>(val_op2));
        }
        else
        {
            val2 = std::get<uint64_t>(val_op2);
        }

        Value result;
        if (type.scalar.is_signed)
        {
            result = (int64_t)(val1 ^ val2);
        }
        else
        {
            result = (uint64_t)(val1 ^ val2);
        }
        SetValue(result_id, result);
    }
    else
    {
        assertxc("Invalid result type, must be vector or int");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
    PropagateElementwiseBinaryInvocationDependence(result_id, op1_id, op2_id);
}

void SPIRVSimulator::Op_ControlBarrier(const Instruction& instruction)
{
    /*
    OpControlBarrier

    Wait for all invocations in the scope restricted tangle to reach the current point of execution before executing
    further instructions.

    Execution is the scope defining the scope restricted tangle affected by this command.

    An invocation will not execute a dynamic instance of this instruction (X') until all invocations in its scope
    restricted tangle have executed all dynamic instances that are program-ordered before X'.

    An invocation will not execute dynamic instances that are program-ordered after a dynamic instance of this
    instruction (X') until all invocations in its scope restricted tangle have executed X'.

    When Execution is Workgroup or larger, behavior is undefined unless all invocations within Execution execute the
    same dynamic instance of this instruction.

    If Semantics is not None, this instruction also serves as an OpMemoryBarrier instruction,
    and also performs and adheres to the description and semantics of an OpMemoryBarrier instruction with the same
    Memory and Semantics operands. This allows atomically specifying both a control barrier and a memory barrier (that
    is, without needing two instructions). If Semantics is None, Memory is ignored.

    Before version 1.3, it is only valid to use this instruction with TessellationControl, GLCompute,
    or Kernel execution models. There is no such restriction starting with version 1.3.

    If used with the TessellationControl execution model, it also implicitly synchronizes the
    Output Storage Class: Writes to Output variables performed by any invocation executed prior to a
    OpControlBarrier are visible to any other invocation proceeding beyond that OpControlBarrier.
    */
    assert(instruction.opcode == spv::Op::OpControlBarrier);

    // This is a nop in our current implementation
}

void SPIRVSimulator::Op_ShiftRightArithmetic(const Instruction& instruction)
{
    /*
    OpShiftRightArithmetic

    Shift the bits in Base right by the number of bits specified in Shift.
    The most-significant bits are filled with the most-significant bit from Base.

    Result Type must be a scalar or vector of integer type.

    The type of each Base and Shift must be a scalar or vector of integer type.
    Base and Shift must have the same number of components.
    The number of components and bit width of the type of Base must be the same as in Result Type.

    Shift is treated as unsigned. The resulting value is undefined if Shift is greater than or equal to the bit
    width of the components of Base.

    Results are computed per component.
    */
    assert(instruction.opcode == spv::Op::OpShiftRightArithmetic);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t base_id   = instruction.words[3];
    uint32_t shift_id  = instruction.words[4];

    const Type&  type      = GetTypeByTypeId(type_id);
    const Type&  base_type = GetTypeByResultId(base_id);
    const Value& base_val  = GetValue(base_id);
    const Value& shift_val = GetValue(shift_id);

    if (type.kind == Type::Kind::Vector)
    {
        Value result     = std::make_shared<VectorV>();
        auto  result_vec = std::get<std::shared_ptr<VectorV>>(result);

        auto vec  = std::get<std::shared_ptr<VectorV>>(base_val);
        auto svec = std::get<std::shared_ptr<VectorV>>(shift_val);

        assertmc((vec->elems.size() == type.vector.elem_count) && (svec->elems.size() == type.vector.elem_count),
                "Vector size mismatch in Op_ShiftRightArithmetic");

        const Type& elem_type = GetTypeByTypeId(type.vector.elem_type_id);
        assertmc(elem_type.kind == Type::Kind::Int,
                "Element type of vector operand is not int in Op_ShiftRightArithmetic");

        for (uint32_t i = 0; i < type.vector.elem_count; ++i)
        {
            uint64_t shift;
            if (std::holds_alternative<uint64_t>(svec->elems[i]))
            {
                shift = std::get<uint64_t>(svec->elems[i]);
            }
            else
            {
                int64_t s_shift = std::get<int64_t>(svec->elems[i]);
                assertmc(s_shift >= 0, "Shift value is less than zero, this is undefined behaviour");
                shift = (uint64_t)s_shift;
            }

            assertmc(
                shift <= elem_type.scalar.width,
                "Shift operand is greater than the bit width of base. This is undefined behaviour");

            uint64_t elem_result;
            if (std::holds_alternative<uint64_t>(vec->elems[i]))
            {
                elem_result = std::get<uint64_t>(vec->elems[i]);
            }
            else if (std::holds_alternative<int64_t>(vec->elems[i]))
            {
                elem_result = bit_cast<uint64_t>(std::get<int64_t>(vec->elems[i]));
            }
            else
            {
                assertxc("Invalid operand types in Op_ShiftRightArithmetic vector");
            }

            elem_result = ArithmeticRightShiftUnsigned(elem_result, shift, elem_type.scalar.width);

            if (elem_type.scalar.is_signed)
            {
                result_vec->elems.push_back(bit_cast<int64_t>(elem_result));
            }
            else
            {
                result_vec->elems.push_back(elem_result);
            }
        }

        SetValue(result_id, result);
    }
    else if (type.kind == Type::Kind::Int)
    {
        uint64_t shift;
        if (std::holds_alternative<uint64_t>(shift_val))
        {
            shift = std::get<uint64_t>(shift_val);
        }
        else
        {
            int64_t s_shift = std::get<int64_t>(shift_val);
            assertmc(s_shift >= 0, "Shift value is less than zero, this is undefined behaviour");
            shift = (uint64_t)s_shift;
        }

        assertmc(shift <= base_type.scalar.width,
                "Shift operand is greater than the bit width of base. This is undefined behaviour");

        uint64_t result;
        if (std::holds_alternative<uint64_t>(base_val))
        {
            result = ArithmeticRightShiftUnsigned(std::get<uint64_t>(base_val), shift, base_type.scalar.width);
        }
        else if (std::holds_alternative<int64_t>(base_val))
        {
            result = ArithmeticRightShiftUnsigned(
                bit_cast<uint64_t>(std::get<int64_t>(base_val)), shift, base_type.scalar.width);
        }
        else
        {
            assertxc("Invalid operand types in Op_ShiftRightArithmetic");
        }

        if (type.scalar.is_signed)
        {
            SetValue(result_id, bit_cast<int64_t>(result));
        }
        else
        {
            SetValue(result_id, result);
        }
    }
    else
    {
        assertxc("Invalid result type in Op_ShiftRightArithmetic, must be vector or int");
    }

    TransferFlags(result_id, instruction.words[3]);
    TransferFlags(result_id, instruction.words[4]);
}

void SPIRVSimulator::Op_GroupNonUniformAll(const Instruction& instruction)
{
    /*
    OpGroupNonUniformAll

    Evaluates a predicate for all tangled invocations within the Execution scope,
    resulting in true if predicate evaluates to true for all tangled invocations within the Execution scope, otherwise
    the result is false.

    Result Type must be a Boolean type.

    Execution is the scope defining the scope restricted tangle affected by this command. It must be Subgroup.

    Predicate must be a Boolean type.

    An invocation will not execute a dynamic instance of this instruction (X') until all
    invocations in its scope restricted tangle have executed all dynamic instances that are program-ordered before X'.
    */
    assert(instruction.opcode == spv::Op::OpGroupNonUniformAll);

    uint32_t type_id      = instruction.words[1];
    uint32_t result_id    = instruction.words[2];
    uint32_t exec_id      = instruction.words[3];
    uint32_t predicate_id = instruction.words[4];

    // TODO: Group op warnings

    SetValue(result_id, GetValue(predicate_id));
    TransferFlags(result_id, predicate_id);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_GroupNonUniformAny(const Instruction& instruction)
{
    /*
    OpGroupNonUniformAny

    Evaluates a predicate for all tangled invocations within the Execution scope, resulting in
    true if predicate evaluates to true for any tangled invocations within the Execution scope, otherwise the result is
    false.

    Result Type must be a Boolean type.

    Execution is the scope defining the scope restricted tangle affected by this command. It must be Subgroup.

    Predicate must be a Boolean type.

    An invocation will not execute a dynamic instance of this instruction (X') until all invocations in its scope
    restricted tangle have executed all dynamic instances that are program-ordered before X'.
    */
    assert(instruction.opcode == spv::Op::OpGroupNonUniformAny);

    uint32_t type_id      = instruction.words[1];
    uint32_t result_id    = instruction.words[2];
    uint32_t exec_id      = instruction.words[3];
    uint32_t predicate_id = instruction.words[4];

    // TODO: Group op warnings

    SetValue(result_id, GetValue(predicate_id));
    TransferFlags(result_id, predicate_id);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_GroupNonUniformBallot(const Instruction& instruction)
{
    /*
    OpGroupNonUniformBallot

    Result is a bitfield value combining the Predicate value from all tangled invocations within the Execution scope
    that execute the same dynamic instance of this instruction. The bit is set to 1 if the corresponding invocation is
    part of the tangled invocations within the Execution scope and the Predicate for that invocation evaluated to true;
    otherwise, it is set to 0.

    Result Type must be a vector of four components of integer type scalar, whose Width operand is 32 and whose
    Signedness operand is 0.

    Result is a set of bitfields where the first invocation is represented in the lowest bit of the first vector
    component and the last (up to the size of the scope) is the higher bit number of the last bitmask needed to
    represent all bits of the invocations in the scope restricted tangle.

    Execution is the scope defining the scope restricted tangle affected by this command.

    Predicate must be a Boolean type.

    An invocation will not execute a dynamic instance of this instruction (X') until all invocations in its scope
    restricted tangle have executed all dynamic instances that are program-ordered before X'.
    */
    assert(instruction.opcode == spv::Op::OpGroupNonUniformBallot);

    uint32_t type_id      = instruction.words[1];
    uint32_t result_id    = instruction.words[2];
    uint32_t exec_id      = instruction.words[3];
    uint32_t predicate_id = instruction.words[4];

    // TODO: Group op warnings

    const Type& type = GetTypeByTypeId(type_id);
    assertmc(type.kind == Type::Kind::Vector, "Op_GroupNonUniformBallot output must be a vector");
    assertmc(type.vector.elem_count == 4,
            "Op_GroupNonUniformBallot output vector must have 4 elements");

    const Type& elem_type = GetTypeByTypeId(type.vector.elem_type_id);
    assertmc(elem_type.kind == Type::Kind::Int,
            "Op_GroupNonUniformBallot output vector element type must be int");
    assertmc(!elem_type.scalar.is_signed,
            "Op_GroupNonUniformBallot output vector element type must be unsigned");
    assertmc(elem_type.scalar.width == 32,
            "Op_GroupNonUniformBallot output vector element type have 32 bit width");

    const Value& predicate_val = GetValue(predicate_id);
    assertmc(std::holds_alternative<uint64_t>(predicate_val), "Invalid type for boolean predicate");

    Value result  = MakeDefault(type_id);
    auto& vec     = std::get<std::shared_ptr<VectorV>>(result);
    vec->elems[3] = std::get<uint64_t>(predicate_val);

    SetValue(result_id, result);
    TransferFlags(result_id, predicate_id);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_GroupNonUniformBallotBitCount(const Instruction& instruction)
{
    /*
    OpGroupNonUniformBallotBitCount

    Result is the number of bits that are set to 1 in Value, considering only the bits in Value required to represent
    all bits of the scope restricted tangle.

    Result Type must be a scalar of integer type, whose Signedness operand is 0.

    Execution is the scope defining the scope restricted tangle affected by this command. It must be Subgroup.

    The identity I for Operation is 0.

    Value must be a vector of four components of integer type scalar, whose Width operand is 32 and whose Signedness
    operand is 0.

    Value is a set of bitfields where the first invocation is represented in the lowest bit of the first vector
    component and the last (up to the size of the scope) is the higher bit number of the last bitmask needed to
    represent all bits of the invocations in the scope restricted tangle.

    An invocation will not execute a dynamic instance of this instruction (X') until all invocations in its scope
    restricted tangle have executed all dynamic instances that are program-ordered before X'.
    */
    assert(instruction.opcode == spv::Op::OpGroupNonUniformBallotBitCount);

    uint32_t type_id     = instruction.words[1];
    uint32_t result_id   = instruction.words[2];
    uint32_t exec_id     = instruction.words[3];
    uint32_t group_op_id = instruction.words[4];
    uint32_t value_id    = instruction.words[5];

    // TODO: Group op warnings

    const Value& value    = GetValue(value_id);
    const Type&  type     = GetTypeByTypeId(type_id);
    const Type&  val_type = GetTypeByResultId(value_id);

    bool arb_count = false;
    SetValue(result_id, (uint64_t)CountSetBits(value, GetTypeID(value_id), &arb_count));
    TransferFlags(result_id, value_id);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_GroupNonUniformBroadcastFirst(const Instruction& instruction)
{
    /*
    OpGroupNonUniformBroadcastFirst

    Result is the Value of the invocation from the tangled invocations with the lowest id within the Execution scope
    to all tangled invocations within the Execution scope.

    Result Type must be a scalar or vector of floating-point type, integer type, or Boolean type.

    Execution is the scope defining the scope restricted tangle affected by this command. It must be Subgroup.

    The type of Value must be the same as Result Type.

    An invocation will not execute a dynamic instance of this instruction (X') until all invocations in its scope
    restricted tangle have executed all dynamic instances that are program-ordered before X'.
    */
    assert(instruction.opcode == spv::Op::OpGroupNonUniformBroadcastFirst);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t exec_id   = instruction.words[3];
    uint32_t value_id  = instruction.words[4];

    // TODO: Group op warnings

    SetValue(result_id, GetValue(value_id));
    TransferFlags(result_id, value_id);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_GroupNonUniformElect(const Instruction& instruction)
{
    /*
    OpGroupNonUniformElect

    Result is true only in the tangled invocation with the lowest id within the Execution scope, otherwise result is
    false.

    Result Type must be a Boolean type.

    Execution is the scope defining the scope restricted tangle affected by this command. It must be Subgroup.

    An invocation will not execute a dynamic instance of this instruction (X') until all invocations in its scope
    restricted tangle have executed all dynamic instances that are program-ordered before X'.
    */
    assert(instruction.opcode == spv::Op::OpGroupNonUniformElect);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t exec_id   = instruction.words[3];
    uint32_t value_id  = instruction.words[4];

    // TODO: Group op warnings

    SetValue(result_id, (uint64_t)1);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_GroupNonUniformFMax(const Instruction& instruction)
{
    /*
    OpGroupNonUniformFMax

    A floating point maximum group operation of all Value operands contributed by all tangled invocations within the
    Execution scope.

    Result Type must be a scalar or vector of floating-point type.

    Execution is the scope defining the scope restricted tangle affected by this command. It must be Subgroup.

    The identity I for Operation is -INF. If Operation is ClusteredReduce, ClusterSize must be present.

    The type of Value must be the same as Result Type. The method used to perform the group operation on the contributed
    Value(s) from the tangled invocations is implementation defined. From the set of Value(s) provided by the tangled
    invocations within a subgroup, if for any two Values one of them is a NaN, the other is chosen. If all Value(s) that
    are used by the current invocation are NaN, then the result is an undefined value.

    ClusterSize is the size of cluster to use. ClusterSize must be a scalar of integer type, whose Signedness operand is
    0. ClusterSize must come from a constant instruction. Behavior is undefined unless ClusterSize is at least 1 and a
    power of 2. If ClusterSize is greater than the size of the scope, executing this instruction results in undefined
    behavior.

    An invocation will not execute a dynamic instance of this instruction (X') until all invocations in its
    scope restricted tangle have executed all dynamic instances that are program-ordered before X'.
    */
    assert(instruction.opcode == spv::Op::OpGroupNonUniformFMax);

    uint32_t type_id        = instruction.words[1];
    uint32_t result_id      = instruction.words[2];
    uint32_t exec_id        = instruction.words[3];
    uint32_t Operation      = instruction.words[4];
    uint32_t value_id       = instruction.words[5];
    uint32_t clustersize_id = instruction.words[6];

    // TODO: Group op warnings

    SetValue(result_id, GetValue(value_id));
    TransferFlags(result_id, value_id);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_GroupNonUniformFAdd(const Instruction& instruction)
{
    /*
    OpGroupNonUniformFAdd

    A floating point add group operation of all Value operands contributed by all tangled invocations within the
    Execution scope.
    */
    assert(instruction.opcode == spv::Op::OpGroupNonUniformFAdd);

    uint32_t type_id        = instruction.words[1];
    uint32_t result_id      = instruction.words[2];
    uint32_t exec_id        = instruction.words[3];
    uint32_t Operation      = instruction.words[4];
    uint32_t value_id       = instruction.words[5];
    uint32_t clustersize_id = instruction.words[6];

    SetValue(result_id, GetValue(value_id));
    TransferFlags(result_id, value_id);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_GroupNonUniformFMin(const Instruction& instruction)
{
    /*
    OpGroupNonUniformFMin

    A floating point minimum group operation of all Value operands contributed by all tangled invocations within the
    Execution scope.

    Result Type must be a scalar or vector of floating-point type.

    Execution is the scope defining the scope restricted tangle affected by this command. It must be Subgroup.

    The identity I for Operation is +INF. If Operation is ClusteredReduce, ClusterSize must be present.

    The type of Value must be the same as Result Type. The method used to perform the group operation on the contributed
    Value(s) from the tangled invocations is implementation defined. From the set of Value(s) provided by the tangled
    invocations within a subgroup, if for any two Values one of them is a NaN, the other is chosen. If all Value(s) that
    are used by the current invocation are NaN, then the result is an undefined value.

    ClusterSize is the size of cluster to use. ClusterSize must be a scalar of integer type, whose Signedness operand is
    0. ClusterSize must come from a constant instruction. Behavior is undefined unless ClusterSize is at least 1 and a
    power of 2. If ClusterSize is greater than the size of the scope, executing this instruction results in undefined
    behavior.

    An invocation will not execute a dynamic instance of this instruction (X') until all invocations in its scope
    restricted tangle have executed all dynamic instances that are program-ordered before X'.
    */
    assert(instruction.opcode == spv::Op::OpGroupNonUniformFMin);

    uint32_t type_id        = instruction.words[1];
    uint32_t result_id      = instruction.words[2];
    uint32_t exec_id        = instruction.words[3];
    uint32_t Operation      = instruction.words[4];
    uint32_t value_id       = instruction.words[5];
    uint32_t clustersize_id = instruction.words[6];

    // TODO: Group op warnings

    SetValue(result_id, GetValue(value_id));
    TransferFlags(result_id, value_id);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_GroupNonUniformIAdd(const Instruction& instruction)
{
    /*
    OpGroupNonUniformIAdd

    An integer add group operation of all Value operands contributed by all tangled invocations within the Execution
    scope.

    Result Type must be a scalar or vector of integer type.

    Execution is the scope defining the scope restricted tangle affected by this command. It must be Subgroup.

    The identity I for Operation is 0. If Operation is ClusteredReduce, ClusterSize must be present.

    The type of Value must be the same as Result Type.

    ClusterSize is the size of cluster to use. ClusterSize must be a scalar of integer type, whose Signedness operand is
    0. ClusterSize must come from a constant instruction. Behavior is undefined unless ClusterSize is at least 1 and a
    power of 2. If ClusterSize is greater than the size of the scope, executing this instruction results in undefined
    behavior.

    An invocation will not execute a dynamic instance of this instruction (X') until all invocations in its scope
    restricted tangle have executed all dynamic instances that are program-ordered before X'.
    */
    assert(instruction.opcode == spv::Op::OpGroupNonUniformIAdd);

    uint32_t type_id        = instruction.words[1];
    uint32_t result_id      = instruction.words[2];
    uint32_t exec_id        = instruction.words[3];
    uint32_t Operation      = instruction.words[4];
    uint32_t value_id       = instruction.words[5];
    uint32_t clustersize_id = instruction.words[6];

    // TODO: Group op warnings

    SetValue(result_id, GetValue(value_id));
    TransferFlags(result_id, value_id);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_GroupNonUniformShuffle(const Instruction& instruction)
{
    /*
    OpGroupNonUniformShuffle

    Result is the Value of the invocation identified by the id Id.

    Result Type must be a scalar or vector of floating-point type, integer type, or Boolean type.

    Execution is the scope defining the scope restricted tangle affected by this command.

    The type of Value must be the same as Result Type.

    Id must be a scalar of integer type, whose Signedness operand is 0.

    The resulting value is undefined if Id is not part of the scope restricted tangle, or is greater than or equal to
    the size of the scope.

    An invocation will not execute a dynamic instance of this instruction (X') until all invocations in its scope
    restricted tangle have executed all dynamic instances that are program-ordered before X'.
    */
    assert(instruction.opcode == spv::Op::OpGroupNonUniformShuffle);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t exec_id   = instruction.words[3];
    uint32_t value_id  = instruction.words[4];
    uint32_t id_id     = instruction.words[5];

    // TODO: Group op warnings

    SetValue(result_id, GetValue(value_id));
    TransferFlags(result_id, value_id);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_GroupNonUniformShuffleXor(const Instruction& instruction)
{
    /*
    OpGroupNonUniformShuffleXor

    Result is the Value of the invocation identified by the current invocation’s id within the scope xor’ed with Mask.

    Result Type must be a scalar or vector of floating-point type, integer type, or Boolean type.

    Execution is the scope defining the scope restricted tangle affected by this command. It must be Subgroup.

    The type of Value must be the same as Result Type.

    Mask must be a scalar of integer type, whose Signedness operand is 0.

    The resulting value is undefined if current invocation’s id within the scope xor’ed with Mask is not part of the scope restricted tangle, or is greater than or equal to the size of the scope.

    An invocation will not execute a dynamic instance of this instruction (X') until all invocations in its scope restricted tangle have executed all dynamic instances that are program-ordered before X'.
    */
    assert(instruction.opcode == spv::Op::OpGroupNonUniformShuffleXor);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t exec_id   = instruction.words[3];
    uint32_t value_id  = instruction.words[4];
    uint32_t mask_id   = instruction.words[5];

    // TODO: Group op warnings

    SetValue(result_id, GetValue(value_id));
    TransferFlags(result_id, value_id);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_GroupNonUniformUMax(const Instruction& instruction)
{
    /*
    OpGroupNonUniformUMax

    An unsigned integer maximum group operation of all Value operands contributed by all tangled invocations within the
    Execution scope.

    Result Type must be a scalar or vector of integer type, whose Signedness operand is 0.

    Execution is the scope defining the scope restricted tangle affected by this command. It must be Subgroup.

    The identity I for Operation is 0. If Operation is ClusteredReduce, ClusterSize must be present.

    The type of Value must be the same as Result Type.

    ClusterSize is the size of cluster to use. ClusterSize must be a scalar of integer type, whose Signedness operand is
    0. ClusterSize must come from a constant instruction. Behavior is undefined unless ClusterSize is at least 1 and a
    power of 2. If ClusterSize is greater than the size of the scope, executing this instruction results in undefined
    behavior.

    An invocation will not execute a dynamic instance of this instruction (X') until all invocations in its scope
    restricted tangle have executed all dynamic instances that are program-ordered before X'.
    */
    assert(instruction.opcode == spv::Op::OpGroupNonUniformUMax);

    uint32_t type_id        = instruction.words[1];
    uint32_t result_id      = instruction.words[2];
    uint32_t exec_id        = instruction.words[3];
    uint32_t Operation      = instruction.words[4];
    uint32_t value_id       = instruction.words[5];
    uint32_t clustersize_id = instruction.words[6];

    // TODO: Group op warnings

    SetValue(result_id, GetValue(value_id));
    TransferFlags(result_id, value_id);
    SetIsArbitrary(result_id);
}


void SPIRVSimulator::Op_GroupNonUniformUMin(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpGroupNonUniformUMin);

    const uint32_t result_id = instruction.words[2];
    const uint32_t value_id  = instruction.words[5];

    SetValue(result_id, GetValue(value_id));
    TransferFlags(result_id, value_id);
    SetIsArbitrary(result_id);
}
void SPIRVSimulator::Op_GroupNonUniformBitwiseAnd(const Instruction& instruction)
{
    /*
    OpGroupNonUniformBitwiseAnd

    A bitwise and group operation of all Value operands contributed by all tangled invocations within the
    Execution scope.

    Result Type must be a scalar or vector of integer type.

    Execution is the scope defining the scope restricted tangle affected by this command. It must be Subgroup.

    The identity I for Operation is ~0. If Operation is ClusteredReduce, ClusterSize must be present.

    The type of Value must be the same as Result Type.

    ClusterSize is the size of cluster to use. ClusterSize must be a scalar of integer type, whose Signedness operand is 0.
    ClusterSize must come from a constant instruction. Behavior is undefined unless ClusterSize is at least 1 and a power of 2.
    If ClusterSize is greater than the size of the scope, executing this instruction results in undefined behavior.

    An invocation will not execute a dynamic instance of this instruction (X') until all invocations in its scope
    restricted tangle have executed all dynamic instances that are program-ordered before X'.
    */
    assert(instruction.opcode == spv::Op::OpGroupNonUniformBitwiseAnd);

    uint32_t type_id        = instruction.words[1];
    uint32_t result_id      = instruction.words[2];
    uint32_t exec_id        = instruction.words[3];
    uint32_t Operation      = instruction.words[4];
    uint32_t value_id       = instruction.words[5];
    uint32_t clustersize_id = instruction.words[6];

    // TODO: Group op warnings

    SetValue(result_id, GetValue(value_id));
    TransferFlags(result_id, value_id);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_GroupNonUniformQuadSwap(const Instruction& instruction)
{
    /*
    Swap the Value of the invocation within the quad with another invocation in the quad using Direction.

    Result Type must be a scalar or vector of floating-point type, integer type, or Boolean type.

    Execution is a Scope, but has no effect on the behavior of this instruction. It must be Subgroup.

    The type of Value must be the same as Result Type.

    Direction is the kind of swap to perform.

    Direction must be a scalar of integer type, whose Signedness operand is 0.

    Direction must come from a constant instruction.

    The value returned in Result is the value provided to Value by another invocation in the same quad scope instance.
    The invocation providing this value is determined according to Direction.

    A Direction of 0 indicates a horizontal swap;
    - Invocations with quad indices of 0 and 1 swap values
    - Invocations with quad indices of 2 and 3 swap values
    A Direction of 1 indicates a vertical swap;
    - Invocations with quad indices of 0 and 2 swap values
    - Invocations with quad indices of 1 and 3 swap values
    A Direction of 2 indicates a diagonal swap;
    - Invocations with quad indices of 0 and 3 swap values
    - Invocations with quad indices of 1 and 2 swap values

    Direction must be one of the above values.

    If a tangled invocation within the quad reads Value from an invocation not part of the tangled invocation within the same quad,
    the resulting value is poison.

    An invocation will not execute a dynamic instance of this instruction (X') until
    all invocations in its quad have executed all dynamic instances that are program-ordered before X'.
     */
    assert(instruction.opcode == spv::Op::OpGroupNonUniformQuadSwap);

    uint32_t type_id      = instruction.words[1];
    uint32_t result_id    = instruction.words[2];
    uint32_t exec_id      = instruction.words[3];
    uint32_t value_id     = instruction.words[4];

    // TODO: Group op warnings

    SetValue(result_id, GetValue(value_id));
    TransferFlags(result_id, value_id);
    SetIsArbitrary(result_id);   uint32_t direction_id = instruction.words[5];
}

void SPIRVSimulator::Op_RayQueryGetIntersectionBarycentricsKHR(const Instruction& instruction)
{
    /*
    OpRayQueryGetIntersectionBarycentricsKHR

    Reserved.
    */
    assert(instruction.opcode == spv::Op::OpRayQueryGetIntersectionBarycentricsKHR);

    uint32_t type_id         = instruction.words[1];
    uint32_t result_id       = instruction.words[2];
    uint32_t ray_query_id    = instruction.words[3];
    uint32_t intersection_id = instruction.words[4];

    if (verbose_)
    {
        std::cout << "Ray Op_RayQueryGetIntersectionBarycentricsKHR is pass-through, creating "
                     "arbitrary dummy value"
                  << std::endl;
    }

    Value result = MakeDefault(type_id);

    SetValue(result_id, result);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_RayQueryGetIntersectionTriangleVertexPositionsKHR(const Instruction& instruction)
{
    /*
    OpRayQueryGetIntersectionTriangleVertexPositionsKHR

    Reserved.
    */
    assert(instruction.opcode == spv::Op::OpRayQueryGetIntersectionTriangleVertexPositionsKHR);

    uint32_t type_id         = instruction.words[1];
    uint32_t result_id       = instruction.words[2];
    uint32_t ray_query_id    = instruction.words[3];
    uint32_t intersection_id = instruction.words[4];

    if (verbose_)
    {
        std::cout << "Ray Op_RayQueryGetIntersectionTriangleVertexPositionsKHR is pass-through, "
                     "creating arbitrary dummy value"
                  << std::endl;
    }

    Value result = MakeDefault(type_id);

    SetValue(result_id, result);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_RayQueryGetIntersectionFrontFaceKHR(const Instruction& instruction)
{
    /*
    OpRayQueryGetIntersectionFrontFaceKHR

    Reserved.
    */
    assert(instruction.opcode == spv::Op::OpRayQueryGetIntersectionFrontFaceKHR);

    uint32_t type_id         = instruction.words[1];
    uint32_t result_id       = instruction.words[2];
    uint32_t ray_query_id    = instruction.words[3];
    uint32_t intersection_id = instruction.words[4];

    if (verbose_)
    {
        std::cout << "Ray Op_RayQueryGetIntersectionFrontFaceKHR is pass-through, creating arbitrary "
                     "dummy value"
                  << std::endl;
    }

    Value result = MakeDefault(type_id);

    SetValue(result_id, result);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_RayQueryGetIntersectionGeometryIndexKHR(const Instruction& instruction)
{
    /*
    OpRayQueryGetIntersectionGeometryIndexKHR

    Reserved.
    */
    assert(instruction.opcode == spv::Op::OpRayQueryGetIntersectionGeometryIndexKHR);

    uint32_t type_id         = instruction.words[1];
    uint32_t result_id       = instruction.words[2];
    uint32_t ray_query_id    = instruction.words[3];
    uint32_t intersection_id = instruction.words[4];

    if (verbose_)
    {
        std::cout << "Ray Op_RayQueryGetIntersectionGeometryIndexKHR is pass-through, creating "
                     "arbitrary dummy value"
                  << std::endl;
    }

    Value result = MakeDefault(type_id);

    SetValue(result_id, result);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_RayQueryGetIntersectionInstanceCustomIndexKHR(const Instruction& instruction)
{
    /*
    OpRayQueryGetIntersectionInstanceCustomIndexKHR

    Reserved.
    */
    assert(instruction.opcode == spv::Op::OpRayQueryGetIntersectionInstanceCustomIndexKHR);

    uint32_t type_id         = instruction.words[1];
    uint32_t result_id       = instruction.words[2];
    uint32_t ray_query_id    = instruction.words[3];
    uint32_t intersection_id = instruction.words[4];

    if (verbose_)
    {
        std::cout << "Ray Op_RayQueryGetIntersectionInstanceCustomIndexKHR is pass-through, creating "
                     "arbitrary dummy value"
                  << std::endl;
    }

    Value result = MakeDefault(type_id);

    SetValue(result_id, result);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_RayQueryGetIntersectionInstanceIdKHR(const Instruction& instruction)
{
    /*
    OpRayQueryGetIntersectionInstanceIdKHR

    Reserved.
    */
    assert(instruction.opcode == spv::Op::OpRayQueryGetIntersectionInstanceIdKHR);

    uint32_t type_id         = instruction.words[1];
    uint32_t result_id       = instruction.words[2];
    uint32_t ray_query_id    = instruction.words[3];
    uint32_t intersection_id = instruction.words[4];

    if (verbose_)
    {
        std::cout << "Ray Op_RayQueryGetIntersectionInstanceIdKHR is pass-through, creating arbitrary "
                     "dummy value"
                  << std::endl;
    }

    Value result = MakeDefault(type_id);

    SetValue(result_id, result);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_RayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR(const Instruction& instruction)
{
    /*
    OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR

    Reserved.
    */
    assert(instruction.opcode == spv::Op::OpRayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR);

    uint32_t type_id         = instruction.words[1];
    uint32_t result_id       = instruction.words[2];
    uint32_t ray_query_id    = instruction.words[3];
    uint32_t intersection_id = instruction.words[4];

    if (verbose_)
    {
        std::cout << "Ray Op_RayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetKHR is "
                     "pass-through, creating arbitrary dummy value"
                  << std::endl;
    }

    Value result = MakeDefault(type_id);

    SetValue(result_id, result);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_RayQueryGetIntersectionPrimitiveIndexKHR(const Instruction& instruction)
{
    /*
    OpRayQueryGetIntersectionPrimitiveIndexKHR

    Reserved.
    */
    assert(instruction.opcode == spv::Op::OpRayQueryGetIntersectionPrimitiveIndexKHR);

    uint32_t type_id         = instruction.words[1];
    uint32_t result_id       = instruction.words[2];
    uint32_t ray_query_id    = instruction.words[3];
    uint32_t intersection_id = instruction.words[4];

    if (verbose_)
    {
        std::cout << "Ray Op_RayQueryGetIntersectionPrimitiveIndexKHR is pass-through, creating "
                     "arbitrary dummy value"
                  << std::endl;
    }

    Value result = MakeDefault(type_id);

    SetValue(result_id, result);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_RayQueryGetIntersectionTKHR(const Instruction& instruction)
{
    /*
    OpRayQueryGetIntersectionTKHR

    Reserved.
    */
    assert(instruction.opcode == spv::Op::OpRayQueryGetIntersectionTKHR);

    uint32_t type_id         = instruction.words[1];
    uint32_t result_id       = instruction.words[2];
    uint32_t ray_query_id    = instruction.words[3];
    uint32_t intersection_id = instruction.words[4];

    if (verbose_)
    {
        std::cout
            << "Ray Op_RayQueryGetIntersectionTKHR is pass-through, creating arbitrary dummy value"
            << std::endl;
    }

    Value result = MakeDefault(type_id);

    SetValue(result_id, result);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_RayQueryGetIntersectionTypeKHR(const Instruction& instruction)
{
    /*
    OpRayQueryGetIntersectionTypeKHR

    Reserved.
    */
    assert(instruction.opcode == spv::Op::OpRayQueryGetIntersectionTypeKHR);

    uint32_t type_id         = instruction.words[1];
    uint32_t result_id       = instruction.words[2];
    uint32_t ray_query_id    = instruction.words[3];
    uint32_t intersection_id = instruction.words[4];

    if (verbose_)
    {
        std::cout
            << "Ray Op_RayQueryGetIntersectionTypeKHR is pass-through, creating arbitrary dummy value"
            << std::endl;
    }

    Value result = MakeDefault(type_id);

    SetValue(result_id, result);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_RayQueryGetIntersectionObjectToWorldKHR(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpRayQueryGetIntersectionObjectToWorldKHR);

    const uint32_t type_id   = instruction.words[1];
    const uint32_t result_id = instruction.words[2];

    // Ray traversal is approximated, so the hit's object-to-world transform is unknown.
    SetValue(result_id, MakeDefault(type_id));
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_RayQueryGetIntersectionWorldToObjectKHR(const Instruction& instruction)
{
    /*
    OpRayQueryGetIntersectionWorldToObjectKHR

    Reserved.
    */
    assert(instruction.opcode == spv::Op::OpRayQueryGetIntersectionWorldToObjectKHR);

    uint32_t type_id         = instruction.words[1];
    uint32_t result_id       = instruction.words[2];
    uint32_t ray_query_id    = instruction.words[3];
    uint32_t intersection_id = instruction.words[4];

    if (verbose_)
    {
        std::cout << "Ray Op_RayQueryGetIntersectionWorldToObjectKHR is pass-through, creating "
                     "arbitrary dummy value"
                  << std::endl;
    }

    Value result = MakeDefault(type_id);

    SetValue(result_id, result);
    SetIsArbitrary(result_id);
}


void SPIRVSimulator::Op_RayQueryConfirmIntersectionKHR(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpRayQueryConfirmIntersectionKHR);
}

void SPIRVSimulator::Op_RayQueryGetIntersectionObjectRayDirectionKHR(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpRayQueryGetIntersectionObjectRayDirectionKHR);

    const uint32_t type_id   = instruction.words[1];
    const uint32_t result_id = instruction.words[2];
    SetValue(result_id, MakeDefault(type_id));
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_RayQueryGetIntersectionObjectRayOriginKHR(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpRayQueryGetIntersectionObjectRayOriginKHR);

    const uint32_t type_id   = instruction.words[1];
    const uint32_t result_id = instruction.words[2];
    SetValue(result_id, MakeDefault(type_id));
    SetIsArbitrary(result_id);
}
void SPIRVSimulator::Op_RayQueryGetWorldRayDirectionKHR(const Instruction& instruction)
{
    /*
    OpRayQueryGetWorldRayDirectionKHR

    Reserved.
    */
    assert(instruction.opcode == spv::Op::OpRayQueryGetWorldRayDirectionKHR);

    uint32_t type_id      = instruction.words[1];
    uint32_t result_id    = instruction.words[2];
    uint32_t ray_query_id = instruction.words[3];

    if (verbose_)
    {
        std::cout
            << "Ray Op_RayQueryGetWorldRayDirectionKHR is pass-through, creating arbitrary dummy value"
            << std::endl;
    }

    Value result = MakeDefault(type_id);

    SetValue(result_id, result);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_RayQueryInitializeKHR(const Instruction& instruction)
{
    /*
    OpRayQueryInitializeKHR

    Reserved.
    */
    assert(instruction.opcode == spv::Op::OpRayQueryInitializeKHR);

    if (verbose_)
    {
        std::cout << "Ray Op_RayQueryInitializeKHR is pass-through, treating as NOP" << std::endl;
    }
}

void SPIRVSimulator::Op_RayQueryProceedKHR(const Instruction& instruction)
{
    /*
    OpRayQueryProceedKHR

    Reserved.
    */
    assert(instruction.opcode == spv::Op::OpRayQueryProceedKHR);

    uint32_t type_id      = instruction.words[1];
    uint32_t result_id    = instruction.words[2];
    uint32_t ray_query_id = instruction.words[3];

    if (verbose_)
    {
        std::cout << "Ray Op_RayQueryProceedKHR is pass-through, creating arbitrary dummy value"
                  << std::endl;
    }

    Value result = MakeDefault(type_id);

    SetValue(result_id, result);
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_TraceRayKHR(const Instruction& instruction)
{
    /*
    OpTraceRayKHR

    For analysis we treat this as a no-op, but ensure the payload is marked
    as arbitrary/uninitialized since it can be written by shaders invoked by the trace.
    */
    assert(instruction.opcode == spv::Op::OpTraceRayKHR);

    if (instruction.word_count < 2)
    {
        return;
    }

    const uint32_t payload_id = instruction.words[instruction.word_count - 1];
    if (payload_id < values_.size() && std::holds_alternative<PointerV>(values_[payload_id]))
    {
        SetFlagsPointee(payload_id, SPS_FLAG_UNINITIALIZED | SPS_FLAG_IS_ARBITRARY | SPS_FLAG_THREAD_SPECIFIC);
    }
}

void SPIRVSimulator::Op_ExecuteCallableKHR(const Instruction& instruction)
{
    /*
    OpExecuteCallableKHR

    Invoke a callable shader

    SBT Index is the index into the SBT table to select callable shader to execute

    Callable Data is a pointer to the callable data to pass into the called shader.
    Callable Data must be the result of an OpVariable with a storage class of CallableDataKHR or IncomingCallableDataKHR.
    SBT Index must be a 32-bit unsigned integer type scalar.
    This instruction is allowed only in RayGenerationKHR, ClosestHitKHR, MissKHR and CallableKHR execution models.
    This instruction is a shader call in
    */

    assert(instruction.opcode == spv::Op::OpExecuteCallableKHR);

    uint32_t sbt_idx_id = instruction.words[1];
    uint32_t callable_data_id = instruction.words[2];

    // TODO:
    // Actually call the shader from the SBT & execute it
    if ((GetFlags(callable_data_id) & (SPS_FLAG_IS_DESCRIPTOR_CANDIDATE | SPS_FLAG_IS_DESCRIPTOR_BUFFER)) != 0)
    {
        assertx("SPIRV Simulator: ABORT - OpExecuteCallableKHR unhandled");
    }

    SetFlags(callable_data_id,
             SPS_FLAG_IS_ARBITRARY | SPS_FLAG_THREAD_SPECIFIC );
}

void SPIRVSimulator::Op_DecorateString(const Instruction& instruction)
{
    /*
    OpDecorateString (OpDecorateStringGOOGLE)

    Add a string Decoration to another <id>.

    Target is the <id> to decorate. It can potentially be any <id> that is a forward reference,
    except it must not be the <id> of an OpDecorationGroup.

    Decoration is a decoration that takes at least one Literal operand, and has only Literal string operands.
    */
    assert(instruction.opcode == spv::Op::OpDecorateString);

    uint32_t type_id    = instruction.words[1];
    uint32_t decoration = instruction.words[2];
    uint32_t literal    = instruction.words[3];
    // uint32_t literal_opt       = instruction.words[4];

    // This is currently a nop, but can be used for debugging later
}

void SPIRVSimulator::Op_ReportIntersectionKHR(const Instruction& instruction)
{
    /*
    OpReportIntersectionKHR

    Reserved
    */
    assert(instruction.opcode == spv::Op::OpReportIntersectionKHR);

    uint32_t type_id      = instruction.words[1];
    uint32_t result_id    = instruction.words[2];
    uint32_t hit          = instruction.words[3];
    uint32_t hit_kind     = instruction.words[4];

    Value result = MakeDefault(type_id);

    if (verbose_)
    {
        std::cout << "Ray OpReportIntersectionKHR is pass-through, creating "
                     "arbitrary dummy value"
                  << std::endl;
    }

    SetValue(result_id, result);
    SetIsArbitrary(result_id);
}


void SPIRVSimulator::Op_IgnoreIntersectionKHR(const Instruction& instruction)
{
    /*
    OpIgnoreIntersectionKHR

    Reserved
    */
    assert(instruction.opcode == spv::Op::OpIgnoreIntersectionKHR);
}

void SPIRVSimulator::Op_TerminateRayKHR(const Instruction& instruction)
{
    /*
    OpTerminateRayKHR

    Reserved
    */
    assert(instruction.opcode == spv::Op::OpTerminateRayKHR);
}

void SPIRVSimulator::Op_CooperativeMatrixLoadKHR(const Instruction& instruction)
{
    /*
    OpCooperativeMatrixLoadKHR

    Load a cooperative matrix through a pointer

    ResultType:                 Cooperative matrix type (type of loaded object)
    Result:                     Loaded cooperative matrix
    Pointer:                    OpTypePointer with type operand scalar or vector
    MemoryLayout:               Layout of of matrix elements in memory;
                                must come from 32bit integer constant instruction
    (optional) Stride:          How elements are spaced in memory; must be scalar integer type
    (optional) Memory Operand:  if present must start with `Memory Operand` literal

    OpCooperativeMatrixLoadKHR %ResultType %Result %Pointer %MemoryLayout %Stride %Memory Operand
    */
    assert(instruction.opcode == spv::Op::OpCooperativeMatrixLoadKHR);
    assertmc(instruction.word_count >= 5, "CooperativeMatrixLoadKHR takes 4 required operands");

    uint32_t type_id        = instruction.words[1];
    uint32_t result_id      = instruction.words[2];
    uint32_t pointer_id     = instruction.words[3];
    uint32_t mem_layout_id  = instruction.words[4];
    uint32_t stride_id      = 0;

    if (instruction.word_count >= 6)
    {
        stride_id = instruction.words[5];
    }
    if (instruction.word_count >= 7)
    {
        const uint32_t memory_access = instruction.words[6];
    }
    else
    {
        assertmc(instruction.word_count == 5 || instruction.word_count == 6,
                "CooperativeMatrixLoadKHR has invalid operand count");
    }

    const Type& result_type = GetTypeByTypeId(type_id);
    assertmc(result_type.kind == Type::Kind::CooperativeMatrixKHR, "Result type must be Cooperative Matrix");

    const Value& pointer_value = GetValue(pointer_id);
    assertmc(std::holds_alternative<PointerV>(pointer_value), "Pointer operand must be a pointer");
    const PointerV& pointer = std::get<PointerV>(pointer_value);

    const uint32_t target_type_id = GetTargetPointerType(pointer);
    const Type&    target_type    = GetTypeByTypeId(target_type_id);
    const bool target_is_scalar =
        target_type.kind == Type::Kind::Int || target_type.kind == Type::Kind::Float;
    const bool target_is_vector =
        target_type.kind == Type::Kind::Vector &&
        (GetTypeByTypeId(target_type.vector.elem_type_id).kind == Type::Kind::Int ||
         GetTypeByTypeId(target_type.vector.elem_type_id).kind == Type::Kind::Float);
    assertmc(target_is_scalar || target_is_vector,
            "Pointer must point to scalar or vector type");

    const Type& component_type = GetTypeByTypeId(result_type.coopMatrix.component_type_id);
    assertmc(component_type.kind == Type::Kind::Int || component_type.kind == Type::Kind::Float,
            "Cooperative matrix component type must be scalar numeric");

    const Type& layout_type = GetTypeByResultId(mem_layout_id);
    assertmc(layout_type.kind == Type::Kind::Int, "MemoryLayout must be an integer scalar");
    assertmc(layout_type.scalar.width == 32, "Memory Layout must be 32-bit wide");

    const int64_t layout = std::get<int64_t>(GetValue(mem_layout_id));
    assertmc(layout == spv::CooperativeMatrixLayoutRowMajorKHR ||
            layout == spv::CooperativeMatrixLayoutColumnMajorKHR,
            "MemoryLayout must be RowMajorKHR or ColumnMajorKHR");

    assertmc(stride_id != 0, "Stride operand is required for RowMajorKHR and ColumnMajorKHR");
    const Type& stride_type = GetTypeByResultId(stride_id);
    assertmc(stride_type.kind == Type::Kind::Int, "Stride must be an integer scalar");
    assertmc(stride_type.scalar.width <= 64, "Stride must fit in 64 bits");

    // As this is a matrix for neural networks or ML it should always
    // be arbitrary data

    SetValue(result_id, MakeDefault(type_id));
    SetIsArbitrary(result_id);

    TransferFlagsFromPointee(result_id, pointer);
}

void SPIRVSimulator::Op_CooperativeMatrixStoreKHR(const Instruction& instruction)
{
    /*
    OpCooperativeMatrixStoreKHR
    Store a cooperative matrix through a pointer

    ! Since cooperativeMatrices always contain arbitrary data for some ML or neural network
    ! workload, we do not need to consider them containing device addresses
    */

    assert(instruction.opcode == spv::Op::OpCooperativeMatrixStoreKHR);
    assertmc(instruction.word_count >= 4, "CooperativeMatrixStoreKHR minimum 3 operands required");

    uint32_t pointer_id    = instruction.words[1];
    uint32_t object_id     = instruction.words[2];
    uint32_t mem_layout_id = instruction.words[3];
    uint32_t stride_id     = 0x0;
    uint32_t mem_operand  = 0x0;

    if (instruction.word_count >= 5)
    {
        stride_id = instruction.words[4];
    }
    if (instruction.word_count >= 6)
    {
        mem_operand = instruction.words[5];
    }

    Type object_type = GetTypeByResultId(object_id);
    assertmc(object_type.kind == Type::Kind::CooperativeMatrixKHR,
            "Object to store must be of CooperativeMatrixType");

    Type pointer_type = GetTypeByResultId(pointer_id);
    assertmc(pointer_type.kind == Type::Kind::Pointer,
            "Must store into pointer");
    //TODO If shader capability enabled, then pointer must point into an array

    Type mem_layout_type = GetTypeByResultId(mem_layout_id);
    assertmc(mem_layout_type.kind == Type::Kind::Int, "Memory layout must be integer");
    assertmc(mem_layout_type.scalar.width == 32, "Memory layout must be 32-bit wide");
    int64_t layout = std::get<int64_t>(GetValue(mem_layout_id));
    assertmc(layout == spv::CooperativeMatrixLayoutRowMajorKHR || layout == spv::CooperativeMatrixLayoutColumnMajorKHR,
            "CooperativeMatrixLayout must be valid");

    if(stride_id != 0x0)
    {
        Type stride_type = GetTypeByResultId(stride_id);
        assertmc(stride_type.kind == Type::Kind::Int, "Stride must be integer type");
    }

    const Value& pointer_value = GetValue(pointer_id);
    const PointerV& pointer = std::get<PointerV>(pointer_value);
    if (!WritePointer(pointer, GetValue(object_id)))
    {
        return;
    }
    TransferFlagsToPointee(pointer_id, object_id);

    if (ValueIsArbitrary(object_id))
    {
        simulation_results_->had_arbitrary_write = true;
    }
    StoredValueMetadataSnapshot stored_meta = MakeStoredValueMetadataSnapshot(object_id);
    InvalidateOverlappingStoredValues(pointer);
    values_stored_[pointer_id] = StoredValueRecord{ object_id, pointer, stored_meta };

    std::pair<std::byte*, uint64_t> resolved_pointer = ResolvePointerV(pointer);
    values_stored_by_memory_location_[MakePointerLocationKey(pointer, resolved_pointer.second)] =
        StoredValueRecord{ object_id, pointer, stored_meta };

    InvalidateDataSourceTraceCache();
}

void SPIRVSimulator::Op_CooperativeMatrixLengthKHR(const Instruction& instruction)
{
    /*
    OpCooperativeMatrixLengthKHR

    Get the number of components of a cooperative matrix accessible
    to the current invocation.

    ResultType: OpTypeInt 32bit wide 0 Signedness
    Type:       CooperativeMatrix
    Result:     length of cooperativeMatrix

    OpCooperativeMatrixLengthKHR %ResultType %Result %Type

    */
    assert(instruction.opcode == spv::Op::OpCooperativeMatrixLengthKHR);

    uint32_t result_type_id = instruction.words[1];
    uint32_t result_id      = instruction.words[2];
    uint32_t type_id        = instruction.words[3];

    Type result_type = GetTypeByTypeId(result_type_id);
    assertmc(result_type.kind == Type::Kind::Int, "Result type must be int scalar");
    assertmc(result_type.scalar.width == 32, "Result type must be 32 bit wide");
    assertmc(result_type.scalar.is_signed == false, "Result type must have 0 signedness");

    Type type = GetTypeByTypeId(type_id);
    assertmc(type.kind == Type::Kind::CooperativeMatrixKHR, "Type must be Cooperative Matrix");

    const Value& rows = GetValue(type.coopMatrix.row_count_id);
    const Value& cols = GetValue(type.coopMatrix.col_count_id);

    const uint32_t result = static_cast<uint32_t>(std::get<uint64_t>(rows) * std::get<uint64_t>(cols));
    const uint32_t* words = &result;
    const Value result_value = MakeScalar(result_id, words);
    SetValue(result_id, result_value, true);
}

void SPIRVSimulator::Op_CooperativeMatrixMulAddKHR(const Instruction& instruction)
{
    /*
    OpCooperativeMatrixMulAddKHR

    Linear-algebraic matrix multiplication of A and B, then adding C component-wise
    How this operation is done (order) is implementation dependent.
    */
    assert(instruction.opcode == spv::Op::OpCooperativeMatrixMulAddKHR);
    assertmc(instruction.word_count == 6 || instruction.word_count == 7,
            "CooperativeMatrixMulAddKHR takes 5 required and 1 optional operand");

    uint32_t result_type_id = instruction.words[1];
    uint32_t result_id      = instruction.words[2];
    uint32_t matrix_A_id    = instruction.words[3];
    uint32_t matrix_B_id    = instruction.words[4];
    uint32_t matrix_C_id    = instruction.words[5];
    uint32_t coop_mat_operands = 0x00;

    if (instruction.word_count == 7)
    {
        coop_mat_operands = static_cast<uint32_t>(instruction.words[6]);
    }

    const Type& result_type = GetTypeByTypeId(result_type_id);
    assertmc(result_type.kind == Type::Kind::CooperativeMatrixKHR, "Result must be of type cooperative Matrix");
    assertmc(std::get<uint64_t>(GetValue(result_type.coopMatrix.use_id)) == spv::CooperativeMatrixUseMatrixAccumulatorKHR,
            "Use of result must be MatrixAccumulatorKHR");

    const Type& matrix_A_type = GetTypeByResultId(matrix_A_id);
    assertmc(matrix_A_type.kind == Type::Kind::CooperativeMatrixKHR, "Matrix A must be of type cooperative Matrix");
    assertmc(std::get<uint64_t>(GetValue(matrix_A_type.coopMatrix.use_id)) == spv::CooperativeMatrixUseMatrixAKHR,
            "Use of matrix A must be MatrixAKHR");
    const Type& matrix_B_type = GetTypeByResultId(matrix_B_id);
    assertmc(matrix_B_type.kind == Type::Kind::CooperativeMatrixKHR, "Matrix B must be of type cooperative Matrix");
    assertmc(std::get<uint64_t>(GetValue(matrix_B_type.coopMatrix.use_id)) == spv::CooperativeMatrixUseMatrixBKHR,
            "Use of matrix B must be MatrixBKHR");
    const Type& matrix_C_type = GetTypeByResultId(matrix_C_id);
    assertmc(matrix_C_type.kind == Type::Kind::CooperativeMatrixKHR, "Matrix C must be of type cooperative Matrix");
    assertmc(std::get<uint64_t>(GetValue(matrix_C_type.coopMatrix.use_id)) == spv::CooperativeMatrixUseMatrixAccumulatorKHR,
            "Use of matrix C must be MatrixAccumulatorKHR");

    const uint32_t result_rows = std::get<uint64_t>(GetValue(result_type.coopMatrix.row_count_id));
    const uint32_t result_cols = std::get<uint64_t>(GetValue(result_type.coopMatrix.col_count_id));
    const uint32_t matrix_A_rows = std::get<uint64_t>(GetValue(matrix_A_type.coopMatrix.row_count_id));
    const uint32_t matrix_A_cols = std::get<uint64_t>(GetValue(matrix_A_type.coopMatrix.col_count_id));
    const uint32_t matrix_B_rows = std::get<uint64_t>(GetValue(matrix_B_type.coopMatrix.row_count_id));
    const uint32_t matrix_B_cols = std::get<uint64_t>(GetValue(matrix_B_type.coopMatrix.col_count_id));
    const uint32_t matrix_C_rows = std::get<uint64_t>(GetValue(matrix_C_type.coopMatrix.row_count_id));
    const uint32_t matrix_C_cols = std::get<uint64_t>(GetValue(matrix_C_type.coopMatrix.col_count_id));

    assertmc(matrix_A_cols == matrix_B_rows, "Matrix size mismatch for multiplication");
    assertmc(matrix_B_cols == matrix_C_cols && matrix_A_rows == matrix_C_rows, "Matrix size mismatch for addition");
    assertmc(matrix_A_rows == result_rows, "Matrix size mismatch, result wrong row count");
    assertmc(matrix_B_cols == result_cols, "Matrix size mismatch, result wrong column count");

    // Check the operands if passed
    const bool matrix_A_signed = (coop_mat_operands & spv::CooperativeMatrixOperandsMatrixASignedComponentsKHRMask);
    const bool matrix_B_signed = (coop_mat_operands & spv::CooperativeMatrixOperandsMatrixBSignedComponentsKHRMask);
    const bool matrix_C_signed = (coop_mat_operands & spv::CooperativeMatrixOperandsMatrixCSignedComponentsKHRMask);
    const bool matrix_result_signed = (coop_mat_operands & spv::CooperativeMatrixOperandsMatrixResultSignedComponentsKHRMask);
    const bool saturating_accumulation = (coop_mat_operands & spv::CooperativeMatrixOperandsSaturatingAccumulationKHRMask);

    const Type mat_a_component_t = GetTypeByTypeId(matrix_A_type.coopMatrix.component_type_id);
    const Type mat_b_component_t = GetTypeByTypeId(matrix_B_type.coopMatrix.component_type_id);
    const Type mat_c_component_t = GetTypeByTypeId(matrix_C_type.coopMatrix.component_type_id);
    const Type result_component_type = GetTypeByTypeId(result_type.coopMatrix.component_type_id);

    const bool all_float_components = result_component_type.kind == Type::Kind::Float &&
                                      mat_a_component_t.kind == Type::Kind::Float &&
                                      mat_b_component_t.kind == Type::Kind::Float &&
                                      mat_c_component_t.kind == Type::Kind::Float;
    const bool all_integer_components = result_component_type.kind == Type::Kind::Int &&
                                      mat_a_component_t.kind == Type::Kind::Int &&
                                      mat_b_component_t.kind == Type::Kind::Int &&
                                      mat_c_component_t.kind == Type::Kind::Int;

    assertmc(all_float_components || all_integer_components,
            "CooperativeMatrixMulAddKHR currently supports all-float or all-integer component type combinations");

    if (all_float_components)
    {
        assertmc(!saturating_accumulation,
            "Saturating accumulation is only supported for integer cooperative matrices");
    }

    // Assume this is always arbitrary data
    Value result_matrix = MakeDefault(result_type_id);

    SetValue(result_id, result_matrix);
    SetIsArbitrary(result_id);

    uint64_t flags = 0x0;
    ExtractFlags(matrix_A_id, flags);
    ExtractFlags(matrix_B_id, flags);
    ExtractFlags(matrix_C_id, flags);
    TransferFlags(result_id, flags);
}

void SPIRVSimulator::Op_TensorReadARM(const Instruction& instruction)
{
    // Reading arbitrary data
    // Return the expected number of arbitrary values
    assert(instruction.opcode == spv::Op::OpTensorReadARM);

    uint32_t type_id    = instruction.words[1];
    uint32_t result_id  = instruction.words[2];
    uint32_t tensor_id  = instruction.words[3];
    uint32_t coords_id  = instruction.words[4];
    std::optional<uint32_t> tensor_ops = 
        instruction.word_count >= 6 ? std::optional<uint32_t>(instruction.words[5]) : std::nullopt;
#ifdef DEBUG_BUILD
    // result type is valid?
    Type result_type = GetTypeByTypeId(type_id);
    assertm(result_type.kind == Type::Kind::Int || result_type.kind == Type::Kind::Float ||
            result_type.kind == Type::Kind::Array && GetTypeByTypeId(result_type.array.elem_type_id).kind == Type::Kind::Int ||
            result_type.kind == Type::Kind::Array && GetTypeByTypeId(result_type.array.elem_type_id).kind == Type::Kind::Float,
            "TensorRead result must be scalar or array of scalars");

    // tensor is ranked and coords match rank?
    Type tensor_t = GetTypeByResultId(tensor_id);
    assertm(tensor_t.tensor.rank_id.has_value(), "TensorRead tensor must be ranked");
    Value rank = GetValue(tensor_t.tensor.rank_id.value());
    Type coord_type = GetTypeByResultId(coords_id);
    Value coord_count = GetValue(coord_type.array.length_id);
    assertm(std::get<uint64_t>(rank) == std::get<uint64_t>(coord_count),
            "TensorRead number of coords must be equal to rank of tensor");
    assertm(GetTypeByTypeId(coord_type.array.elem_type_id).kind == Type::Kind::Int,
            "TensorRead coords must be integer type scalars");

    // legal tensor operand?
    if (tensor_ops.has_value())
    {
        assertm(tensor_ops.value() != 0x4, "MakeElementAvailableARM illegal for TensorRead");
    }
#endif
    SetValue(result_id, MakeDefault(type_id));
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_TensorWriteARM(const Instruction& instruction)
{
    // Writing arbitrary data is not interesting
    // checks for correctness and NoOp
    assert(instruction.opcode == spv::Op::OpTensorWriteARM);

    uint32_t tensor_id = instruction.words[1];
    uint32_t coords_id = instruction.words[2];
    uint32_t object_id = instruction.words[3];
    std::optional<uint32_t> tensor_ops = 
        instruction.word_count >= 5 ? std::optional<uint32_t>(instruction.words[4]) : std::nullopt;

#ifdef DEBUG_BUILD
    // tensor is ranked and coords match rank?
    Type tensor_type = GetTypeByResultId(tensor_id);
    assertm(tensor_type.tensor.rank_id.has_value(), "TensorWrite tensor must be ranked");
    Value rank = GetValue(tensor_type.tensor.rank_id.value());
    Type coord_type = GetTypeByResultId(coords_id);
    Value coord_count = GetValue(coord_type.array.length_id);
    assertm(std::get<uint64_t>(rank) == std::get<uint64_t>(coord_count),
            "TensorWrite number of coords must be equal to rank of tensor");
    assertm(GetTypeByTypeId(coord_type.array.elem_type_id).kind == Type::Kind::Int,
            "TensorWrite coords must be integer type scalars");

    // check object type valid?
    Type object_type = GetTypeByResultId(object_id);
    assertm(object_type.kind == Type::Kind::Int || object_type.kind == Type::Kind::Float ||
            object_type.kind == Type::Kind::Array && GetTypeByTypeId(object_type.array.elem_type_id).kind == Type::Kind::Int ||
            object_type.kind == Type::Kind::Array && GetTypeByTypeId(object_type.array.elem_type_id).kind == Type::Kind::Float,
            "TensorWrite result must be scalar or array of scalars");
    if (object_type.kind == Type::Kind::Array)
    {
        Type array_elem_type = GetTypeByTypeId(object_type.array.elem_type_id);
        assertm(array_elem_type.kind == GetTypeByTypeId(tensor_type.tensor.element_type_id).kind,
                "TensorWrite object must be type contained in tensor");
    }
    else {
        assertm(object_type.kind == GetTypeByTypeId(tensor_type.tensor.element_type_id).kind,
                "TensorWrite object must be type contained in tensor");
    }
#endif
    // Do nothing, since we are writing arbitrary data into tensor
}

void SPIRVSimulator::Op_TensorQuerySizeARM(const Instruction& instruction)
{
    // Get the size along one of the dimensions
    assert(instruction.opcode == spv::Op::OpTensorQuerySizeARM);

    uint32_t type_id      = instruction.words[1];
    uint32_t result_id    = instruction.words[2];
    uint32_t tensor_id    = instruction.words[3];
    uint32_t dimension_id = instruction.words[4];
#ifdef DEBUG_BUILD
    assertm(GetTypeByTypeId(type_id).kind == Type::Kind::Int, "TensorQuerySize result type must be integer scalar");

    assertm(GetTypeByResultId(tensor_id).tensor.rank_id.has_value(), "TensorQuerySize tensor must be ranked");

    assertm(GetTypeByResultId(dimension_id).kind == Type::Kind::Int, "TensorQuerySize dimension must be given as integer scalar");
#endif
    SetValue(result_id, MakeDefault(type_id));
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_GraphConstantARM(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpGraphConstantARM);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];
    uint32_t graph_const_id = instruction.words[3];

    assertm(GetTypeByTypeId(type_id).kind == Type::Kind::TensorARM, "GraphConstantARM result type must be TensorARM");

    SetValue(result_id, MakeDefault(type_id));
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_GraphEntryPointARM(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpGraphEntryPointARM);

    uint32_t graph_id = instruction.words[1];

    assertm(GetTypeByResultId(graph_id).kind == Type::Kind::GraphARM, "GraphEntryPointARM must be return GraphARM type");
}

void SPIRVSimulator::Op_GraphARM(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpGraphARM);

    uint32_t type_id   = instruction.words[1];
    uint32_t result_id = instruction.words[2];

    assertm(GetTypeByTypeId(type_id).kind == Type::Kind::GraphARM, "GraphConstantARM result type must be GraphARM");

    SetValue(result_id, MakeDefault(type_id));
    SetIsArbitrary(result_id);
}

void SPIRVSimulator::Op_GraphInputARM(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpGraphInputARM);
    // Nothing to do here
}

void SPIRVSimulator::Op_GraphSetOutputARM(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpGraphSetOutputARM);
    // Nothing to do here
}

void SPIRVSimulator::Op_GraphEndARM(const Instruction& instruction)
{
    assert(instruction.opcode == spv::Op::OpGraphEndARM);
    // Nothing to do here
}

} // namespace SPIRVSimulator
