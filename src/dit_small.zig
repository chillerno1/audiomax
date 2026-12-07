//! Stable Audio 3 Small-Music DiT with standard self- and cross-attention.
const abi = @import("kernel_abi");
const dit = @import("dit.zig");

pub const IO_CHANNELS = dit.IO_CHANNELS;
pub const NUM_MEMORY_TOKENS = dit.NUM_MEMORY_TOKENS;
pub const EMBED_DIM = abi.AM_DIT_SMALL_EMBED_DIM;
pub const DEPTH = abi.AM_DIT_SMALL_DEPTH;
pub const NUM_HEADS = abi.AM_DIT_SMALL_NUM_HEADS;
pub const FF_INNER = abi.AM_DIT_SMALL_FF_INNER;
pub const Shape = dit.Shape;
pub const filename = "dit_sm-music_f16.npz";
pub const key_count = 441;
pub const DiT = dit.Model(EMBED_DIM, DEPTH, NUM_HEADS, FF_INNER, filename, key_count, false);
pub const PreparedContext = DiT.Context;
