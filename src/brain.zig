const std = @import("std");
const lib = @import("main.zig");

const Float: type = lib.Float;
const Vector2: type = lib.Vector2;

const DROPOUT = 0.01;

pub const Brain =  struct {
    const numEyes = 10;
    const numOutputs = 6;

    const hidden_0 = 8;
    const hidden_1 = 5;
    

    const Weight_0 = [hidden_0] [numEyes] Float;
    const Bias_0 = [hidden_0] Float;

    const Weight_1 = [hidden_1] [hidden_0] Float;
    const Bias_1 = [hidden_1] Float;

    const Weight_2 = [numOutputs] [hidden_1] Float;

    weight_0: Weight_0,
    bias_0: Bias_0,

    weight_1: Weight_1,
    bias_1: Bias_1,

    weight_2: Weight_2,

    eyes: [numEyes] Vector2,

    score: Float,

    broadMutScale: Float,
    eyeMutScale: Float,
    sparseMutChance: Float,
    sparseMutScale: Float,
    metaMutScale: Float,

    pub fn init(rng: *std.Random) Brain {
        var self: Brain = undefined;
        fillMatrixRandom(rng, &self.weight_0);
        fillArrayRandom(rng, &self.bias_0);
        fillMatrixRandom(rng, &self.weight_1);
        fillArrayRandom(rng, &self.bias_1);
        fillMatrixRandom(rng, &self.weight_2);

        for (0..numEyes) |i| self.eyes[i] = .{10 * rng.floatNorm(Float), 10 * rng.floatNorm(Float)};

        self.broadMutScale = 0.01;
        self.eyeMutScale = 1;
        self.sparseMutChance = 0.001;
        self.sparseMutScale = 1;
        self.metaMutScale = 0.01;

        return self;
    }

    pub fn automutate(self: *Brain, rng: *std.Random, ) void {
        self.mutate(rng, self.broadMutScale, self.eyeMutScale);
        self.sparsemutate(rng, self.sparseMutChance, self.sparseMutScale);
        
        self.broadMutScale += self.metaMutScale * rng.floatNorm(Float);
        self.eyeMutScale += self.metaMutScale * rng.floatNorm(Float);
        self.sparseMutChance += self.metaMutScale * rng.floatNorm(Float);
        self.sparseMutChance = @abs(self.sparseMutChance);
        self.sparseMutChance = @mod(self.sparseMutChance, 1);
        self.sparseMutScale += self.metaMutScale * rng.floatNorm(Float);
        self.metaMutScale += self.metaMutScale * rng.floatNorm(Float);

        if (rng.float(Float) <= 0.01) {
            self.metaMutScale = 0.01;
        }
    }

    pub fn mutate(self: *Brain, rng: *std.Random, scale: Float, eyeScale: Float) void {
        mutMatrixRandom(rng, &self.weight_0, scale);
        mutArrayRandom(rng, &self.bias_0, scale);
        mutMatrixRandom(rng, &self.weight_1, scale);
        mutArrayRandom(rng, &self.bias_1, scale);
        mutMatrixRandom(rng, &self.weight_2, scale);

        for (0..numEyes) |i| self.eyes[i] += .{eyeScale * rng.floatNorm(Float), eyeScale * rng.floatNorm(Float)};
    }

    pub fn sparsemutate(self: *Brain, rng: *std.Random, chance: Float, scale: Float) void {
        sparsemutMatrixRandom(rng, &self.weight_0, chance, scale);
        sparsemutArrayRandom(rng, &self.bias_0, chance, scale);
        sparsemutMatrixRandom(rng, &self.weight_1, chance, scale);
        sparsemutArrayRandom(rng, &self.bias_1, chance, scale);
        sparsemutMatrixRandom(rng, &self.weight_2, chance, scale);
    }

    fn fillMatrixRandom(rng: *std.Random, x: anytype) void {
        for (0..x.len) |i| {
            for (0..x[i].len) |j| x[i][j] = rng.floatNorm(Float);
        }
    } 

    fn fillArrayRandom(rng: *std.Random, x: anytype) void {
        for (0..x.len) |i| x[i] = rng.floatNorm(Float);
    } 

    fn mutMatrixRandom(rng: *std.Random, x: anytype, scale: Float) void {
        for (0..x.len) |i| {
            for (0..x[i].len) |j| x[i][j] += scale * rng.floatNorm(Float);
        }
    } 

    fn mutArrayRandom(rng: *std.Random, x: anytype, scale: Float) void {
        for (0..x.len) |i| x[i] = scale * rng.floatNorm(Float);
    } 

    fn sparsemutMatrixRandom(rng: *std.Random, x: anytype, chance: Float, scale: Float) void {
        for (0..x.len) |i| {
            for (0..x[i].len) |j| {
                if (rng.float(Float) <= chance) x[i][j] += scale * rng.floatNorm(Float);
            }
        }
    } 

    fn sparsemutArrayRandom(rng: *std.Random, x: anytype, chance: Float, scale: Float) void {
        for (0..x.len) |i| {
            if (rng.float(Float) <= chance) x[i] = scale * rng.floatNorm(Float);
        }
    } 


    pub fn readEyesAndEval(self: Brain, walls: anytype, pos: Vector2, vel: Vector2, rng: *std.Random) [numOutputs] Float {
        const normVel = lib.normalized(vel);
        var inputs: [numEyes] Float = undefined;
        for (0..numEyes) |i| {
            var minDist = lib.magnitude(self.eyes[i]);
            const rotEye = lib.applyDir(self.eyes[i], normVel);
            for (walls) |wall| {
                if (lib.lineIntersectionPoint(.{pos, pos + rotEye}, wall)) |p| {
                    const mag = lib.magnitude(p - pos);
                    minDist = @min(minDist, mag);
                }
            }
            inputs[i] = minDist;
        }
        return self.evaluate(inputs, rng);
    }

    pub fn evaluate(self: Brain, input: [numEyes] Float, rng: *std.Random) [numOutputs] Float {
        var layer_0 = MatMul(self.weight_0, input);
        for (0..layer_0.len) |i| layer_0[i] += self.bias_0[i];
        for (0..layer_0.len) |i| {
            layer_0[i] = activation(layer_0[i]);
            // if (rng.float(Float) <= DROPOUT) {
            //     layer_0[i] = 0;
            // }
        }
        
        var layer_1 = MatMul(self.weight_1, layer_0);
        for (0..layer_1.len) |i| layer_1[i] += self.bias_1[i];
        for (0..layer_1.len) |i| {
            layer_1[i] = activation(layer_1[i]);
            // if (rng.float(Float) <= DROPOUT) {
            //     layer_1[i] = 0;
            // }
        }
        
        const out = MatMul(self.weight_2, layer_1);

        _ = rng;
        //out[0] = -1;
        return out;
    }

};

fn activation(x: anytype) @TypeOf(x) {
    return 2/(1+std.math.exp(-x)) - 1;
}

fn MatMul(matrix: anytype, vector: anytype) [matrix.len] Float {
    var out: [matrix.len] Float = @splat(0);
    for (0..matrix.len) |i| {
        for (0..matrix[i].len) |j| {
            out[i] += matrix[i][j] * vector[j];
        }
    }
    return out;
}