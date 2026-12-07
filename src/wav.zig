//! SAME-L audio layout conversion and little-endian PCM16 WAV I/O.
const std = @import("std");

pub const sample_rate = 44_100;
pub const channels = 2;
pub const patch_size = 256;
pub const samples_per_latent = 4096;

const Allocator = std.mem.Allocator;

fn durationSamples(seconds: f64) !f64 {
    const samples = seconds * sample_rate;
    if (!std.math.isFinite(samples) or samples < 0) return error.InvalidAudioDuration;
    return samples;
}

fn sampleCount(value: f64) !usize {
    // The unsigned integer range ends immediately below 2^pointer_bits.
    if (value >= @as(f64, @floatFromInt(@as(u128, 1) << @bitSizeOf(usize)))) return error.AudioTooLong;
    return @intFromFloat(value);
}

pub fn latentsForSeconds(seconds: f64) !usize {
    const samples = try durationSamples(seconds);
    return @max(1, try sampleCount(@ceil(samples / samples_per_latent)));
}

/// Match Python's round(seconds * 44100), including ties to even.
pub fn samplesForSeconds(seconds: f64) !usize {
    const samples = try durationSamples(seconds);
    const lower = @floor(samples);
    const fraction = samples - lower;
    const round_up = fraction > 0.5 or (fraction == 0.5 and @mod(lower, 2.0) == 1.0);
    return sampleCount(lower + @as(f64, @floatFromInt(@intFromBool(round_up))));
}

/// Compacts the channels-first buffer and returns its trimmed prefix. The
/// caller retains the original allocation and must free that full slice.
pub fn trimAudio(audio: []f32, seconds: f64) ![]f32 {
    if (audio.len % channels != 0) return error.InvalidAudioShape;
    const frames = audio.len / channels;
    const kept = @min(frames, try samplesForSeconds(seconds));
    if (kept < frames) std.mem.copyForwards(f32, audio[kept..][0..kept], audio[frames..][0..kept]);
    return audio[0 .. kept * channels];
}

/// [1, 512, patches] -> [2, patches * 256]. Caller owns the result.
pub fn patchedDecode(allocator: Allocator, patches: []align(1) const f32) ![]f32 {
    return rearrange(allocator, patches, .decode);
}

/// [2, samples] -> [1, 512, samples / 256]. Caller owns the result.
pub fn patchAudio(allocator: Allocator, audio: []align(1) const f32) ![]f32 {
    return rearrange(allocator, audio, .encode);
}

fn rearrange(allocator: Allocator, input: []align(1) const f32, comptime direction: enum { encode, decode }) ![]f32 {
    if (input.len % (channels * patch_size) != 0) return error.InvalidAudioShape;
    const output = try allocator.alloc(f32, input.len);
    const patches = input.len / (channels * patch_size);
    const frames = patches * patch_size;
    for (0..channels) |channel| {
        for (0..patches) |patch| {
            for (0..patch_size) |sample| {
                const audio_index = channel * frames + patch * patch_size + sample;
                const patch_index = (channel * patch_size + sample) * patches + patch;
                if (direction == .decode) {
                    output[audio_index] = input[patch_index];
                } else {
                    output[patch_index] = input[audio_index];
                }
            }
        }
    }
    return output;
}

pub const Format = struct {
    sample_rate: u32 = 44_100,
    channels: u16 = 2,
};

pub const Audio = struct {
    samples: []f32,
    sample_rate: u32,

    pub fn deinit(self: Audio, allocator: Allocator) void {
        allocator.free(self.samples);
    }
};

const header_size = 44;

fn put(comptime T: type, bytes: []u8, offset: usize, value: T) void {
    std.mem.writeInt(T, bytes[offset..][0..@sizeOf(T)], value, .little);
}

fn get(comptime T: type, bytes: []const u8, offset: usize) T {
    return std.mem.readInt(T, bytes[offset..][0..@sizeOf(T)], .little);
}

/// Input is channels-first. Caller owns the returned RIFF bytes.
pub fn encodeWavBytes(allocator: Allocator, samples: []align(1) const f32, format: Format) ![]u8 {
    if (format.channels == 0 or format.channels > 2 or format.sample_rate == 0)
        return error.UnsupportedWavFormat;
    if (samples.len % format.channels != 0) return error.InvalidAudioShape;
    const block_align = format.channels * @sizeOf(i16);
    const byte_rate = std.math.mul(u32, format.sample_rate, block_align) catch return error.UnsupportedWavFormat;
    if (samples.len > (std.math.maxInt(u32) - (header_size - 8)) / @sizeOf(i16))
        return error.AudioTooLong;
    for (samples) |sample| if (!std.math.isFinite(sample)) return error.NonFiniteAudio;

    const data_size: u32 = @intCast(samples.len * @sizeOf(i16));
    const bytes = try allocator.alloc(u8, header_size + @as(usize, data_size));
    @memcpy(bytes[0..4], "RIFF");
    put(u32, bytes, 4, data_size + (header_size - 8));
    @memcpy(bytes[8..16], "WAVEfmt ");
    put(u32, bytes, 16, 16);
    put(u16, bytes, 20, 1);
    put(u16, bytes, 22, format.channels);
    put(u32, bytes, 24, format.sample_rate);
    put(u32, bytes, 28, byte_rate);
    put(u16, bytes, 32, block_align);
    put(u16, bytes, 34, 16);
    @memcpy(bytes[36..40], "data");
    put(u32, bytes, 40, data_size);

    const frames = samples.len / format.channels;
    for (0..frames) |frame| {
        for (0..format.channels) |channel| {
            const pcm: i16 = @intFromFloat(std.math.clamp(samples[channel * frames + frame], -1, 1) * 32767.0);
            put(i16, bytes, header_size + frame * block_align + channel * @sizeOf(i16), pcm);
        }
    }
    return bytes;
}

pub const Pcm = struct {
    bytes: []const u8,
    sample_rate: u32,
    channels: u16,

    pub fn frames(self: Pcm) usize {
        return self.bytes.len / (self.channels * @sizeOf(i16));
    }

    pub fn sample(self: Pcm, frame: usize, channel: usize) f32 {
        const index = frame * self.channels + @min(channel, self.channels - 1);
        return @as(f32, @floatFromInt(get(i16, self.bytes, index * 2))) / 32767.0;
    }
};

/// Validate and borrow the original PCM bytes without allocating a float buffer.
pub fn inspectPcm(bytes: []const u8) !Pcm {
    if (bytes.len < 12 or !std.mem.eql(u8, bytes[0..4], "RIFF") or !std.mem.eql(u8, bytes[8..12], "WAVE"))
        return error.InvalidWav;
    const riff_size: usize = get(u32, bytes, 4);
    if (riff_size < 4 or riff_size > bytes.len - 8) return error.InvalidWav;
    const end = riff_size + 8;
    var format: ?[]const u8 = null;
    var data: ?[]const u8 = null;
    var offset: usize = 12;
    while (offset < end) {
        if (end - offset < 8) return error.InvalidWav;
        const id = bytes[offset..][0..4];
        const size: usize = get(u32, bytes, offset + 4);
        offset += 8;
        if (size > end - offset or size % 2 > end - offset - size) return error.InvalidWav;
        const chunk = bytes[offset..][0..size];
        if (std.mem.eql(u8, id, "fmt ") and format == null) format = chunk;
        if (std.mem.eql(u8, id, "data") and data == null) data = chunk;
        offset += size + size % 2;
    }

    const fmt = format orelse return error.InvalidWav;
    const pcm = data orelse return error.InvalidWav;
    if (fmt.len < 16) return error.InvalidWav;
    const input_channels = get(u16, fmt, 2);
    const rate = get(u32, fmt, 4);
    if (get(u16, fmt, 0) != 1 or get(u16, fmt, 14) != 16 or
        (input_channels != 1 and input_channels != 2) or rate == 0)
        return error.UnsupportedWavFormat;

    const block_align = input_channels * @sizeOf(i16);
    if (get(u16, fmt, 12) != block_align or pcm.len % block_align != 0) return error.InvalidWav;
    return .{ .bytes = pcm, .sample_rate = rate, .channels = input_channels };
}

/// Decodes mono or stereo PCM16 into channels-first stereo, preserving rate.
pub fn decodeWavBytes(allocator: Allocator, bytes: []const u8) !Audio {
    const pcm = try inspectPcm(bytes);
    const frames = pcm.frames();
    const samples = try allocator.alloc(f32, frames * channels);
    for (0..channels) |channel| {
        for (0..frames) |frame| samples[channel * frames + frame] = pcm.sample(frame, channel);
    }
    return .{ .samples = samples, .sample_rate = pcm.sample_rate };
}

pub fn writeWav(allocator: Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8, samples: []align(1) const f32, format: Format) !void {
    const bytes = try encodeWavBytes(allocator, samples, format);
    defer allocator.free(bytes);
    try dir.writeFile(io, .{ .sub_path = path, .data = bytes });
}

pub fn readWav(allocator: Allocator, io: std.Io, dir: std.Io.Dir, path: []const u8) !Audio {
    const bytes = try dir.readFileAlloc(io, path, allocator, .limited(@as(usize, std.math.maxInt(u32)) + 8));
    defer allocator.free(bytes);
    return decodeWavBytes(allocator, bytes);
}
