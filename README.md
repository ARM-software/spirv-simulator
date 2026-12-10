# spirv-simulator

The SPIR-V simulator helps graphics API tracing and post-processing tools find device addresses that may change between
capture and replay. It identifies where a shader uses physical-storage-buffer pointers (pbuffer pointers) and reports
the data sources that contributed their bits. A caller can use those results and the memory markings to find the
original host updates and substitute replay addresses.

The simulator focuses on relevant data that may affect tracked types. It follows known branch conditions and explores
additional control-flow paths when conditions are arbitrary. It can represent accesses over a dense range without
evaluating each invocation separately when the supplied data and shader operations support that representation.

![SPIR-V simulation flow from shader and host inputs through execution and lineage tracking to pointer findings, writebacks, and coverage flags](docs/simulator-overview.svg)

[SVG](docs/simulator-overview.svg) · [JPG](docs/simulator-overview.jpg) · [Terminology](Terminology.md)

**The simulator is still in early development. Coordinate with the maintainers before integrating it.**

## Build and run

The bundled dependencies require CMake 3.22.1 or newer and a C++20 compiler. Configuration uses Python 3 for SPIRV-Tools
and normally needs network access to sync its dependencies and fetch GoogleTest.

```sh
git submodule update --init --recursive
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

Run the standalone CLI on a SPIR-V binary. The CLI uses default simulation inputs and prints the pbuffer pointers and
bit components it finds.

```sh
./build/spirv_simulator --verbose test_shaders/aztec_ruins_shader_4.spv
```

For the simulator's SPIR-V header include, set `SPIRV_HEADERS_PRESENT=1` to use a compatible system-installed header.
The build still uses the bundled SPIRV-Tools by default.

```sh
cmake -S . -B build -DCMAKE_CXX_FLAGS="-DSPIRV_HEADERS_PRESENT=1"
```

## Library integration

Link against the `spirv_simulator_lib` CMake target. The public interface is in
[framework/spirv_simulator.hpp](framework/spirv_simulator.hpp).

```cpp
#include <spirv_simulator.hpp>
#include <util.hpp>

void SimulateShader(const std::string& path,
                    SPIRVSimulator::SimulationData& inputs,
                    SPIRVSimulator::MemoryFlagTracker& tracker,
                    SPIRVSimulator::SimulationResults& results)
{
    SPIRVSimulator::SPIRVSimulator simulator(util::ReadFile(path), &tracker, &inputs, &results);
    simulator.Run();
}
```

Populate `SimulationData` and register any known host writes in the `MemoryFlagTracker` before running the shader. Keep
the host-side data blocks valid while the simulator uses them and provide their bytes in the layout the shader expects,
such as `std430`.

For repeated runs, callers can pass a shared `InternalPersistentData` and set `SimulationData::shader_id` to enable the
simulator's shader-skipping optimization.

### Inputs

- Select a shader entry point with `entry_point_op_name` or `entry_point_id`. The name takes precedence. The ID is the
  entry-point function ID from `OpEntryPoint`. With neither set, the simulator uses an available entry point.
- Supply host-side bytes for `push_constants`, `specialization_constants`, and `bindings` as needed.
  `specialization_constant_offsets` maps each supplied `SpecId` to a byte offset in the specialization constant block.
  `bindings` maps a descriptor set and binding to a host data block.
- Map each GPU buffer address in `physical_address_buffers` to its size in bytes and a pointer to the corresponding host
  data block. For runtime arrays, `rt_array_lengths` maps a bit-cast host block pointer and a byte offset within that
  block to a length in elements.
- Identify resource descriptor buffers in `descriptor_candidates` by their host block pointers. Each entry may include
  candidate descriptors or an empty list.
- For compute shaders, set `has_compute_num_workgroups` and supply `compute_num_workgroups` when the dispatch dimensions
  are known. Use `base_workgroups` for a nonzero dispatch base. Set `compute_local_size.valid` to use an explicit local
  size. Otherwise, the simulator checks for the `WorkgroupSize` built-in and then the selected entry point's `LocalSize`
  or `LocalSizeId` execution mode.
- For vertex shaders, provide `draw_instances` for a known `InstanceIndex` range and `draw_vertices` for a known
  non-indexed `VertexIndex` range. Supply `draw_parameters` when the base instance, base vertex, and draw index are
  known.

### Results and state

- `physical_address_data` describes discovered pbuffer pointers and their data sources. It can include compressed
  physical-address ranges for multiple pointer slots. `output_candidates` records verified pbuffer pointer candidates
  found in shader writes.
- The simulator can write relevant data back to supplied host buffers and report compressed copies in
  `elementwise_writebacks`. Reuse the host buffers and `MemoryFlagTracker` across related draws or dispatches to carry
  forward writes, markings, and lineage.
- `full_dispatch_needed` signals that write-side tracking needs every invocation for complete coverage.
  `read_side_pointer_coverage_incomplete` separately signals that a thread-specific access could leave pointer-table
  slots unreported. Callers use these flags to decide how to recover coverage.

## Framework details

The main implementation is in [framework/spirv_simulator.cpp](framework/spirv_simulator.cpp). `Instruction` holds the
opcode, word count, and a span of the instruction words. `Type` describes a SPIR-V type and its metadata. `Value` is a
C++ variant that holds the simulator's representation of a SPIR-V value.

Use `GetValue(result_id)` and `SetValue(result_id, value)` to access values by SPIR-V result ID. Use
`ReadPointer(pointer)` and `WritePointer(pointer, value)` to access the correct backing storage. `ReadPointer` returns
an optional value, and `WritePointer` reports whether execution can continue.

## Adding opcode support

1. Declare an opcode handler on `SPIRVSimulator`, for example `void Op_FAdd(const Instruction&);`.

1. Add a dispatch case in `SPIRVSimulator::ExecuteInstruction`.

   ```cpp
   case spv::Op::OpFAdd:
       R(Op_FAdd)
   ```

1. Implement the handler using the decoded instruction words. Write results through `SetValue` and use the pointer
   helpers for memory access. See `Op_Load` and `Op_Store` for examples.
