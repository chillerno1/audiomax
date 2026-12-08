const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const strip = b.option(bool, "strip", "Strip debug symbols and local paths") orelse (optimize != .debug);

    const metal = b.addSystemCommand(&.{
        "xcrun",                     "--sdk", "macosx", "metal", "-O3", "-std=metal4.0",
        "-mmacosx-version-min=27.0", "-I",
    });
    metal.addDirectoryArg(b.path("src"));
    metal.addArg("-I");
    metal.addDirectoryArg(b.path("shaders"));
    metal.addArgs(&.{ "-MMD", "-MF" });
    _ = metal.addDepFileOutputArg2("audiomax.d", .{});
    metal.addArg("-c");
    metal.addFileArg(b.path("shaders/audiomax.metal"));
    metal.addArg("-o");
    const air = metal.addOutputFileArg("audiomax.air");

    const link = b.addSystemCommand(&.{ "xcrun", "--sdk", "macosx", "metallib" });
    link.addFileArg(air);
    link.addArg("-o");
    const metallib = link.addOutputFileArg("audiomax.metallib");
    const install_metallib = b.addInstallBinFile(metallib, "audiomax.metallib");
    b.getInstallStep().dependOn(&install_metallib.step);

    const abi = b.addTranslateC(.{
        .root_source_file = b.path("src/audiomax_abi.h"),
        .target = target,
        .optimize = optimize,
    }).createModule();
    const exe_module = rootModule(b, target, optimize, strip, "src/main.zig");
    exe_module.addImport("kernel_abi", abi);
    const exe = b.addExecutable(.{
        .name = "audiomax",
        .root_module = exe_module,
    });
    b.installArtifact(exe);

    const test_options = b.addOptions();
    test_options.addOptionPath("metallib", metallib);
    const all_tests = b.step("test", "Run core and all model track tests");
    const yue2 = b.createModule(.{
        .root_source_file = b.path("src/yue2.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    yue2.addImport("kernel_abi", abi);
    addYue2Sampler(b, yue2);
    addYue2Sampler(b, exe_module);
    const suites = .{
        .{ "test-core", "Run NPZ, fixture loader, and GPU kernel tests", "src/tests.zig" },
        .{ "test-lora", "Run native adapter parity tests", "src/lora_tests.zig" },
        .{ "test-t5gemma", "Run T5Gemma track tests", "src/t5gemma_tests.zig" },
        .{ "test-dit", "Run DiT track tests", "src/dit_tests.zig" },
        .{ "test-same-l", "Run SAME-L track tests", "src/same_l_tests.zig" },
        .{ "test-sa3-small", "Run Small-Music schema, parity and lifecycle tests", "src/sa3_small_tests.zig" },
        .{ "test-integration", "Run the multi-model HTTP and job runner integration tests", "src/server_tests.zig" },
        .{ "test-yue2-y0", "Run YuE2 shared foundation tests", "src/yue2/y0_tests.zig" },
        .{ "test-yue2-q8", "Run YuE2 Q8 projection and upload parity tests", "src/yue2/q8_tests.zig" },
        .{ "test-yue2-ar", "Run YuE2 autoregressive track tests", "src/yue2/ar_tests.zig" },
        .{ "test-yue2-flow", "Run YuE2 Sound Flow track tests", "src/yue2/flow_tests.zig" },
        .{ "test-yue2-vae", "Run YuE2 VAE track tests", "src/yue2/vae_tests.zig" },
    };
    inline for (suites, 0..) |suite, i| {
        const test_module = rootModule(b, target, optimize, false, suite[2]);
        test_module.addImport("kernel_abi", abi);
        test_module.addOptions("test_options", test_options);
        if (comptime std.mem.startsWith(u8, suite[0], "test-yue2-"))
            test_module.addImport("yue2", yue2);
        if (comptime std.mem.eql(u8, suite[0], "test-integration") or std.mem.eql(u8, suite[0], "test-sa3-small"))
            addYue2Sampler(b, test_module);
        if (i == 0) test_module.linkFramework("Accelerate", .{});
        const run_tests = b.addRunArtifact(b.addTest(.{
            .name = suite[0],
            .root_module = test_module,
        }));
        run_tests.step.dependOn(&install_metallib.step);
        run_tests.stdio = .inherit; // Stream diagnostics and rerun against the live GPU.
        const step = b.step(suite[0], suite[1]);
        step.dependOn(&run_tests.step);
        all_tests.dependOn(step);
    }
}

fn addYue2Sampler(b: *std.Build, module: *std.Build.Module) void {
    module.link_libcpp = true;
    module.addCSourceFile(.{
        .file = b.path("src/yue2/sampling_order.cpp"),
        .flags = &.{ "-O3", "-std=c++17" },
    });
}

fn rootModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, strip: bool, path: []const u8) *std.Build.Module {
    const module = b.createModule(.{
        .root_source_file = b.path(path),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
    });
    module.addIncludePath(b.path("src"));
    module.addCSourceFile(.{
        .file = b.path("src/metal_bridge.m"),
        .flags = &.{ "-O3", "-fobjc-arc", "-Wno-deprecated-declarations" },
    });
    module.linkFramework("Metal", .{});
    module.linkFramework("Foundation", .{});
    return module;
}
