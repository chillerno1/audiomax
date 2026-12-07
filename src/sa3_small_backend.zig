//! Text-to-audio backend for Stable Audio 3 Small-Music.
const sa3 = @import("sa3_backend.zig");
const dit = @import("dit_small.zig");
const codec = @import("same_s.zig");

pub const id = "stable-audio-3-sm-music";
const archives = .{
    .{ .file = "t5gemma_f16.npz", .keys = 137 },
    .{ .file = dit.filename, .keys = dit.key_count },
    .{ .file = codec.filename, .keys = codec.key_count },
};

const Implementation = sa3.Implementation(dit, codec, id, archives, false);
pub const Backend = Implementation.BackendImpl;
pub const Job = Implementation.JobImpl;
