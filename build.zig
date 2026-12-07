const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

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
        .root_source_file = b.path("src/kernel_abi.h"),
        .target = target,
        .optimize = optimize,
    }).createModule();
    const exe_module = rootModule(b, target, optimize, "src/main.zig");
    exe_module.addImport("kernel_abi", abi);
    const exe = b.addExecutable(.{
        .name = "audiomax",
        .root_module = exe_module,
    });
    b.installArtifact(exe);

    const test_module = rootModule(b, target, optimize, "src/tests.zig");
    test_module.addImport("kernel_abi", abi);
    test_module.linkFramework("Accelerate", .{});
    const test_options = b.addOptions();
    test_options.addOptionPath("metallib", metallib);
    test_module.addOptions("test_options", test_options);
    const run_tests = b.addRunArtifact(b.addTest(.{ .root_module = test_module }));
    run_tests.step.dependOn(&install_metallib.step);
    run_tests.stdio = .inherit; // Stream per-shape metrics and rerun against the live GPU.
    b.step("test", "Run NPZ and GPU tests").dependOn(&run_tests.step);
}

fn rootModule(b: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode, path: []const u8) *std.Build.Module {
    const module = b.createModule(.{
        .root_source_file = b.path(path),
        .target = target,
        .optimize = optimize,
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
