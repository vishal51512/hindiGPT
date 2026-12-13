#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using Vec = std::vector<float>;
using Clock = std::chrono::steady_clock;

void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}

struct Reader {
    std::ifstream file;
    explicit Reader(const char *path) : file(path, std::ios::binary) {
        uint32_t one = 1;
        require(*reinterpret_cast<unsigned char *>(&one) == 1 && sizeof(float) == 4 &&
                    std::numeric_limits<float>::is_iec559,
                "requires little-endian IEEE FP32");
        require(integer() == 0x31504748, "expected HGP1 checkpoint");
    }
    uint32_t integer() {
        uint32_t n;
        require(bool(file.read(reinterpret_cast<char *>(&n), 4)), "missing or truncated header");
        return n;
    }
    Vec tensor(size_t n) {
        Vec data(n);
        require(bool(file.read(reinterpret_cast<char *>(data.data()), n * 4)), "short tensor");
        for (float v : data)
            require(std::isfinite(v), "nonfinite weights");
        return data;
    }
};

float dot(const float *x, const float *y, int n) {
    float sum = 0;
#pragma omp simd reduction(+ : sum)
    for (int i = 0; i < n; ++i)
        sum += x[i] * y[i];
    return sum;
}

struct Linear {
    Vec weight, bias;
    Linear(Reader &r, int in, int out) : weight(r.tensor(size_t(in) * out)), bias(r.tensor(out)) {}
    Vec operator()(const Vec &x) const {
        Vec y = bias;
        for (size_t i = 0; i < y.size(); ++i)
            y[i] += dot(x.data(), weight.data() + i * x.size(), x.size());
        return y;
    }
};

struct Norm {
    Vec scale, bias;
    Norm(Reader &r, int d) : scale(r.tensor(d)), bias(r.tensor(d)) {}
    void apply(Vec &x) const {
        float mean = std::accumulate(x.begin(), x.end(), 0.f) / x.size();
        for (float &v : x)
            v -= mean;
        float inv = 1.f / std::sqrt(dot(x.data(), x.data(), x.size()) / x.size() + 1e-5f);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] = x[i] * inv * scale[i] + bias[i];
    }
};

struct Block {
    Linear query, key, value, out, up, down;
    Norm norm1, norm2;
    Vec keys, values;
    Block(Reader &r, int d, int hidden, int ctx)
        : query(r, d, d), key(r, d, d), value(r, d, d), out(r, d, d), up(r, d, hidden),
          down(r, hidden, d), norm1(r, d), norm2(r, d), keys(ctx * d), values(ctx * d) {}

    void step(Vec &x, int pos, int heads) {
        int d = x.size(), width = d / heads;
        Vec q = query(x), k = key(x), v = value(x);
        std::copy(k.begin(), k.end(), keys.begin() + pos * d);
        std::copy(v.begin(), v.end(), values.begin() + pos * d);
        Vec result(d), scores(pos + 1);
        for (int h = 0; h < d; h += width) {
            for (int t = 0; t <= pos; ++t)
                scores[t] =
                    dot(q.data() + h, keys.data() + t * d + h, width) / std::sqrt(float(width));
            float peak = *std::max_element(scores.begin(), scores.end()), total = 0;
            for (float &s : scores)
                total += (s = std::exp(s - peak));
            for (int t = 0; t <= pos; ++t) {
                float p = scores[t] / total;
                for (int j = h; j < h + width; ++j)
                    result[j] += p * values[t * d + j];
            }
        }
        Vec att = out(result);
        for (int i = 0; i < d; ++i)
            x[i] += att[i];
        norm1.apply(x);
        Vec z = up(x);
        for (float &a : z)
            a *= 0.5f * (1.f + std::erf(a / std::sqrt(2.f)));
        Vec ff = down(z);
        for (int i = 0; i < d; ++i)
            x[i] += ff[i];
        norm2.apply(x);
    }
};

struct Config {
    uint32_t vocab, d, heads, layers, hidden, ctx;
    explicit Config(Reader &r)
        : vocab(r.integer()), d(r.integer()), heads(r.integer()), layers(r.integer()),
          hidden(r.integer()), ctx(r.integer()) {
        require(vocab && vocab <= 100000 && d && d <= 2048 && heads && d % heads == 0 && layers &&
                    layers <= 32 && hidden && hidden <= 8192 && ctx && ctx <= 2048,
                "invalid dimensions");
        uint64_t count = (2ull * vocab + ctx) * d + vocab + 2 * d +
                         layers * (4ull * d * d + 2ull * d * hidden + 9 * d + hidden);
        auto start = r.file.tellg();
        r.file.seekg(0, std::ios::end);
        require(count <= 128000000 && 2ull * layers * ctx * d <= 64000000 &&
                    r.file.tellg() - start == std::streamoff(4 * count),
                "invalid payload size");
        r.file.seekg(start);
    }
};

struct Model {
    Config c;
    Vec tokens, positions;
    std::vector<Block> blocks;
    Norm norm;
    Linear lm;
    static std::vector<Block> read_blocks(Reader &r, Config c) {
        std::vector<Block> b;
        for (unsigned i = 0; i < c.layers; ++i)
            b.emplace_back(r, c.d, c.hidden, c.ctx);
        return b;
    }
    explicit Model(Reader &r)
        : c(r), tokens(r.tensor(c.vocab * c.d)), positions(r.tensor(c.ctx * c.d)),
          blocks(read_blocks(r, c)), norm(r, c.d), lm(r, c.d, c.vocab) {}

    Vec forward(const std::vector<int> &ids, size_t start) {
        Vec x(c.d);
        // Starting at zero overwrites every visible K/V row before it is read.
        for (size_t t = start; t < ids.size(); ++t) {
            for (unsigned i = 0; i < c.d; ++i)
                x[i] = tokens[ids[t] * c.d + i] + positions[t * c.d + i];
            for (auto &block : blocks)
                block.step(x, t, c.heads);
        }
        norm.apply(x);
        return lm(x);
    }
};

int number(const char *arg) {
    size_t end;
    int n = std::stoi(arg, &end);
    require(!arg[end] && n >= 0, "invalid integer");
    return n;
}

int main(int argc, char **argv) try {
    require(argc >= 6, "usage: hindi MODEL cached|uncached COUNT LOGITS_FILE|-|bench ID...");
    Reader reader(argv[1]);
    Model model(reader);
    bool cache = std::string(argv[2]) == "cached";
    require(cache || std::string(argv[2]) == "uncached", "invalid mode");
    int count = number(argv[3]);
    require(count && size_t(argc - 5) + count - 1 <= model.c.ctx,
            "invalid count or context overflow");
    std::vector<int> prompt;
    for (int i = 5; i < argc; ++i) {
        int id = number(argv[i]);
        require(unsigned(id) < model.c.vocab, "invalid token");
        prompt.push_back(id);
    }
    std::ofstream dump;
    bool bench = std::string(argv[4]) == "bench";
    bool trace = !bench && std::string(argv[4]) != "-";
    if (trace)
        dump.open(argv[4], std::ios::binary);
    // One request for inference, otherwise one warmup and five timed requests.
    for (int run = bench ? -1 : 0; run < (bench ? 5 : 1); ++run) {
        auto ids = prompt;
        ids.reserve(prompt.size() + count);
        auto start = Clock::now(), first = start;
        for (int i = 0; i < count; ++i) {
            auto logits = model.forward(ids, cache && i ? ids.size() - 1 : 0);
            ids.push_back(std::max_element(logits.begin(), logits.end()) - logits.begin());
            if (!i)
                first = Clock::now();
            if (trace)
                require(
                    bool(dump.write(reinterpret_cast<char *>(logits.data()), logits.size() * 4)),
                    "logit write failed");
        }
        auto end = Clock::now();
        if (run < 0)
            continue;
        std::cout << std::chrono::duration<double>(first - start).count() << ' '
                  << std::chrono::duration<double>(end - first).count();
        for (size_t i = prompt.size(); i < ids.size(); ++i)
            std::cout << ' ' << ids[i];
        std::cout << '\n';
    }
    if (trace) {
        dump.close();
        require(bool(dump), "logit close failed");
    }
    if (!bench)
        return 0;
    std::ifstream status("/proc/self/status");
    for (std::string line; std::getline(status, line);)
        if (line.find("VmHWM:") == 0)
            std::cout << line << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
