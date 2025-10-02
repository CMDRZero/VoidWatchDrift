const std = @import("std");
const brain = @import("brain.zig");

const cast = @import("cast").cast;
const rl = @import("raylib");
const s2s = @import("s2s");

const width = 10;
const walls = polygon([_]Vector2{
    .{ 1, 1 },
    .{ 99, 1 },
    .{ 99, 79 },
    .{ 99 - 30, 79 },
    .{ 99 - 30, 50 },
    .{ 1 + 30, 50 },
    .{ 1 + 30, 79 },
    .{ 1, 79 },
}) ++ polygon([_]Vector2{
    .{ 1 + 2 * width, 1 + 2 * width },
    .{ 99 - width, 1 + width },
    .{ 99 - width, 79 - 2 * width },
    .{ 99 - 30 + width, 79 - 2 * width },
    .{ 99 - 30 + width, 50 - width },
    .{ 1 + 30 - width, 50 - width },
    .{ 1 + 30 - width, 79 - width },
    .{ 1 + width, 79 - width },
});

const finishline: [2]Vector2 = .{ .{ 0, 40 }, .{ 20, 40 } };

const rewardlines: [5][2]Vector2 = .{
    .{.{0, 40}, .{20, 40}},
    .{.{50, 0}, .{50, 20}},
    .{.{100, 40}, .{85, 40}},
    .{.{50, 55}, .{50, 35}},
    .{.{0, 80}, .{15, 65}},
};


var DORENDER: bool = true;


fn polygon(comptime pts: anytype) [pts.len][2]Vector2 {
    var out: [pts.len][2]Vector2 = undefined;
    for (0..pts.len) |i| {
        out[i] = .{ pts[i], pts[(i + 1) % pts.len] };
    }
    return out;
}

fn scoreBrainsThread(brains: [] brain.Brain, offset: usize, skip: usize, finish: []bool, rng: *std.Random) void {
    var idx: usize = offset;
    while (idx < brains.len) : (idx += skip) {
        scoreBrain(&brains[idx], rng);
    }
    finish[offset] = true;
}

pub fn main() !void {
    rl.setTraceLogLevel(@enumFromInt(7));
    rl.initWindow(1000, 800, "Particle Gas");
    defer rl.closeWindow();

    var xoshiro = std.Random.DefaultPrng.init(1234567);
    var rng = xoshiro.random();
    const alloc = std.heap.smp_allocator;

    var brains = try alloc.alloc(brain.Brain, 1024);
    if (deserializeBrains()) |ob| {
        alloc.free(brains);
        brains = ob;
    } else |err| {
        std.debug.print("WARNING: Failed to read cache got {}.\n", .{err});
        for (0..brains.len) |i| brains[i] = .init(&rng);
    }

    // for (0..brains.len) |i| brains[i] = .init(&rng);

    const threadCount = try std.Thread.getCpuCount() - 2;
    std.debug.assert(threadCount <= 128);

    rl.setTargetFPS(50);
    while (!rl.windowShouldClose()) {
        var res: [128] std.Thread = undefined;
        var finish: [128] bool = @splat(false);
        for (0..threadCount) |id| {
            res[id] = try std.Thread.spawn(.{}, scoreBrainsThread, .{brains, id, threadCount, &finish, &rng});
        }
        try serializeBrains(brains);

        for (0..threadCount) |id| {
            while (!finish[id]) {
                rl.beginDrawing();
                rl.endDrawing();
            }
            res[id].join();
        }

        var maxi: usize = 0;
        var maxs: Float = -1000;
        for (0..brains.len) |i| {
            const score = brains[i].score;
            if (score > maxs) {
                maxs = score;
                maxi = i;
            }
        }

        const nn = brains[maxi];
        std.debug.print("\nni={}/{}\ns={}\n", .{maxi, brains.len, maxs});
        std.debug.print("BMS: {}\nEMS: {}\nSPC: {}\nSPS: {}\nMMS: {}\n", .{nn.broadMutScale, nn.eyeMutScale, nn.sparseMutChance, nn.sparseMutScale, nn.metaMutScale});

        render(nn, &rng);

        std.mem.sort(brain.Brain, brains, {}, struct {
            fn lessThan(_: void, a: brain.Brain, b: brain.Brain) bool {
                return a.score < b.score;
            }
        }.lessThan);
        for (0..brains.len / 2) |_| {
            const x = rng.uintLessThan(usize, brains.len);
            const y = rng.uintLessThan(usize, brains.len);
            const l = @min(x, y);
            const u = @max(x, y);

            brains[l] = brains[u];
            // brains[l].mutate(&rng, 0.02, 2.0);
            // brains[l].sparsemutate(&rng, 0.003, 1.0);
            // brains[l].sparseMutChance = 0.01;
            // brains[u].sparseMutChance = 0.01;
            brains[l].automutate(&rng);
        }
    }
}

fn render(nn: brain.Brain, rng: *std.Random) void {
    var player: Player = .init;
    player.position = .{ 10, 30 };
    player.velocity = .{0, -1};

    var iter: usize = 0;
    while (!rl.windowShouldClose() and iter <= 1000) : (iter += 1) {
        if (rl.getMouseX() < 100) return;

        rl.beginDrawing();
        defer rl.endDrawing();
        rl.clearBackground(.black);
        rl.drawFPS(0, 0);

        rl.drawCircleV(rayVec(player.position), 5.0, .white);
        rl.drawLineV(rayVec(player.position), rayVec(player.position + player.velocity), .white);

        const rawInput = nn.readEyesAndEval(walls, player.position, player.velocity, rng);
        const input: Player.Input = .{
            .wDown = rawInput[0] >= 0,
            .sDown = rawInput[1] >= 0,
            .aDown = rawInput[4] >= 0,
            .dDown = rawInput[5] >= 5,
            .mouse = .{rawInput[2], rawInput[3]},
        };

        const normVel = normalized(player.velocity);

        const rotM = applyDir(input.mouse, normVel);
        rl.drawLineV(rayVec(player.position), rayVec(player.position + rotM), .yellow);
        rl.drawCircleV(rayVec(player.position + rotM), 3, .yellow);

        if (input.wDown) {
            rl.drawText("w", 500, 750, 50, .white);
        } else if (input.sDown) {
            rl.drawText("s", 400, 750, 50, .white);
        } else {
            if (input.dDown) rl.drawText("d", 300, 750, 50, .white);
            if (input.aDown) rl.drawText("a", 600, 750, 50, .white);
        }


        for (walls) |wall| {
            rl.drawLineV(rayVec(wall[0]), rayVec(wall[1]), .red);
        }

        for (rewardlines) |wall| {
            rl.drawLineV(rayVec(wall[0]), rayVec(wall[1]), .blue);
        }

        
        for (nn.eyes) |eye| {
            const rotEye = applyDir(eye, normVel);
            rl.drawLineV(rayVec(player.position), rayVec(player.position + rotEye), @bitCast([_]u8{0x00, 0xFF, 0x00, 0x40}));
            var inter: Vector2 = player.position + rotEye;
            var minDist = magnitude(rotEye);
            for (walls) |wall| {
                if (lineIntersectionPoint(.{player.position, player.position + rotEye}, wall)) |p| {
                    const mag = magnitude(p - player.position);
                    minDist = @min(minDist, mag);
                    if (mag == minDist) inter = p;
                }
            }
            rl.drawCircleV(rayVec(inter), 2, .green);
        }

        player.tick(input);
        if (player.velocity[0] == 0 and player.velocity[1] == 0) break;
    }
}

fn scoreBrain(nn: *brain.Brain, rng: *std.Random) void {
    var player: Player = .init;
    player.position = .{ 10, 30 };
    player.velocity = .{0, -1};

    var score: Float = 0;
    var checkPointNum: usize = 1;

    var oldMouse: Vector2 = @splat(0);

    for (0..1_000) |_| {
        const rawInput = nn.readEyesAndEval(walls, player.position, player.velocity, rng);
        const input: Player.Input = .{
            .wDown = rawInput[0] >= 0,
            .sDown = rawInput[1] >= 0,
            .aDown = rawInput[4] >= 0,
            .dDown = rawInput[5] >= 5,
            .mouse = .{rawInput[2], rawInput[3]},
        };
        defer oldMouse = input.mouse;

        const oldPos = player.position;
        player.tick(input);
        if (player.velocity[0] == 0 and player.velocity[1] == 0) break;

        const checkpoint = rewardlines[checkPointNum];
        if (lineIntersectionPoint(.{oldPos, player.position}, checkpoint)) |_| {
            checkPointNum = (checkPointNum + 1) % rewardlines.len;
            score += 100;
        }

        // const smj = sqrMag(input.mouse - oldMouse);
        // if (sqrMag(input.mouse) < 0.2) {
        //     score -= 0.1;
        // }

        // score -= 1.0 * smj;
    }
    const checkpoint = rewardlines[checkPointNum];

    score += 100 / (1 + 0.1 * magnitude(player.position - mulScalar(checkpoint[0] + checkpoint[1], 0.5)));

    nn.score = score;
}

fn rayVec(vec: Vector2) rl.Vector2 {
    return .{
        .x = 10 * vec[0],
        .y = 10 * vec[1],
    };
}

pub const Player = struct {
    position: Vector2 = @splat(0),
    velocity: Vector2 = @splat(0),

    pub const speedLimit: comptime_float = 40;
    pub const driftCorr: comptime_float = 4;
    pub const accelMag: comptime_float = 0.1;

    pub const dt: comptime_float = 0.02;

    pub const init: Player = .{};

    pub const Input = struct {
        wDown: bool,
        sDown: bool,
        aDown: bool,
        dDown: bool,
        mouse: Vector2,
    };

    pub fn tick(self: *Player, input: Input) void {
        const forward = applyDir(normalized(input.mouse), normalized(self.velocity));
        var accel: Float = 0;
        var sqrVel = sqrMag(self.velocity);
        if (input.wDown) {
            const dv = speedLimit * speedLimit / 100.0;
            const magVel = @sqrt(sqrVel);
            const eff = 1 / (1 + std.math.exp(magVel / 100 - dv));
            if (sqrVel <= (speedLimit + 5) * (speedLimit + 5)) {
                accel = eff * 10 * accelMag;
            }
            self.velocity += mulScalar(push(self.velocity, forward), driftCorr * dt);
            const oldSqrVel = sqrVel;
            sqrVel = sqrMag(self.velocity);
            self.velocity = mulScalar(self.velocity, (0.01 + oldSqrVel) / (0.01 + sqrVel));
        } else if (input.sDown) {
            const scale = std.math.pow(Float, 0.02, dt);
            self.velocity = mulScalar(self.velocity, scale);
            sqrVel *= scale * scale;
        } else {
            if (input.aDown) self.velocity += mulScalar(forward, 50 * accelMag * dt);
            if (input.dDown) self.velocity = project(self.velocity, forward);
        }

        if (sqrVel > speedLimit * speedLimit) {
            self.velocity = mulScalar(self.velocity, std.math.pow(Float, speedLimit * speedLimit / sqrVel, dt));
        }

        self.velocity += mulScalar(forward, accel * dt);
        const oldpos = self.position;
        self.position += mulScalar(self.velocity, dt);
        for (walls) |wall| {
            if (lineIntersectionPoint(.{oldpos, self.position}, wall)) |_| {
                self.position = oldpos;
                self.velocity = @splat(0);
                break;
            }
        }
    }
};

pub fn push(target: Vector2, line: Vector2) Vector2 {
    const length = magnitude(target);
    const prod = (normalized(line)[0] * target[0] + normalized(line)[1] * target[1]);
    const kv = (prod + length) / 2; //Gives nicer turns, but less snapped in backwards feel
    //float kv = prod; //more control going backwards, but kinda confusing
    const proj = mulScalar(normalized(line), kv);

    const mid = mulScalar(normalized(normalized(target) + normalized(line)), length / 2);

    return proj - mulScalar(target, 0.5) + mid;
}

pub fn project(target: Vector2, normline: Vector2) Vector2 {
    //const length = magnitude(target);
    const prod = (normline[0] * target[0] + normline[1] * target[1]);
    //const kv = (prod + length) / 2; //Gives nicer turns, but less snapped in backwards feel
    const kv = prod; //more control going backwards, but kinda confusing
    const proj = mulScalar(normline, kv);

   return proj;
}

pub const Float = f32;
pub const Vector2 = @Vector(2, Float);
pub fn mulScalar(v: Vector2, k: Float) Vector2 {
    return Vector2{ k, k } * v;
}

pub fn applyDir(vec: Vector2, normDir: Vector2) Vector2 {
    return .{
        vec[0] * normDir[0] - vec[1] * normDir[1],
        vec[0] * normDir[1] + vec[1] * normDir[0],
    };
}

pub fn unapplyDir(vec: Vector2, normDir: Vector2) Vector2 {
    return applyDir(vec, .{ normDir[0], -normDir[1] });
}

pub fn magnitude(vec: anytype) Float {
    return @sqrt(@reduce(.Add, vec * vec));
}

pub fn sqrMag(vec: anytype) Float {
    return @reduce(.Add, vec * vec);
}

pub fn normalized(vec: anytype) @TypeOf(vec) {
    const sqrmag = @reduce(.Add, vec * vec);
    if (sqrmag == 0) {
        @branchHint(.unlikely);
        return @splat(0);
    }
    const dividend: @TypeOf(vec) = @splat(@sqrt(sqrmag));
    return vec / dividend;
}

pub fn lineIntersectionPoint(a: [2]@Vector(2, f32), b: [2]@Vector(2, f32)) ?@Vector(2, f32) {
    const ax = a[0][0];
    const ay = a[0][1];
    const bx = a[1][0];
    const by = a[1][1];
    const cx = b[0][0];
    const cy = b[0][1];
    const dx = b[1][0];
    const dy = b[1][1];

    const denom = (ax - bx) * (cy - dy) - (ay - by) * (cx - dx);
    if (denom == 0.0) return null; // parallel or collinear

    // Solve using line-line intersection formula
    const t = ((ax - cx) * (cy - dy) - (ay - cy) * (cx - dx)) / denom;
    const u = ((ax - cx) * (ay - by) - (ay - cy) * (ax - bx)) / denom;

    // Only valid if intersection point lies *on both segments*
    if (t < 0.0 or t > 1.0 or u < 0.0 or u > 1.0) return null;

    const ix = ax + t * (bx - ax);
    const iy = ay + t * (by - ay);

    return @Vector(2, f32){ ix, iy };
}

test "line intersection with point" {
    const a: [2]@Vector(2, f32) = .{ .{0,0}, .{2,2} };
    const b: [2]@Vector(2, f32) = .{ .{0,2}, .{2,0} };

    const res = lineIntersectionPoint(a, b);
    try std.testing.expect(res != null);
    if (res) |p| {
        try std.testing.expectApproxEqAbs(1.0, p[0], 1e-6);
        try std.testing.expectApproxEqAbs(1.0, p[1], 1e-6);
    }

    const c: [2]@Vector(2, f32) = .{ .{3,3}, .{4,4} };
    try std.testing.expect(lineIntersectionPoint(a, c) == null);
}

fn serializeBrains(brains: [] brain.Brain) !void {
    var file = try std.fs.cwd().createFile("cache/brains.s2s", .{});
    defer file.close();
    var buffer: [1024] u8 = undefined;
    var write = file.writer(&buffer);
    const writer: *std.Io.Writer = &write.interface;

    try s2s.serialize(writer, [] brain.Brain, brains);
}

fn deserializeBrains() ![] brain.Brain {
    var file = try std.fs.cwd().openFile("cache/brains.s2s", .{.mode = .read_only});
    defer file.close();
    var buffer: [1024] u8 = undefined;
    var read = file.reader(&buffer);
    const reader: *std.Io.Reader = &read.interface;

    var heap = std.heap.DebugAllocator(.{}).init;

    return try s2s.deserializeAlloc(reader, [] brain.Brain, heap.allocator());
}

