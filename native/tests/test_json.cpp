#include "tokspur/json.hpp"
#include "tokspur/gguf.hpp"
#include "tokspur/unicode.hpp"

#include <array>
#include <functional>
#include <iostream>
#include <random>

namespace {
size_t checks = 0;
void require(bool condition, const char* message) {
    ++checks;
    if (!condition) throw std::runtime_error(message);
}
void rejected(const std::function<void()>& action) {
    ++checks;
    try { action(); } catch (const tokspur::FormatError&) { return; }
    throw std::runtime_error("invalid JSON request accepted");
}

void basics() {
    const auto object = tokspur::parse_json(R"({"text":"\ufeffusing café\u0000","ids":[0,1,4294967295],"flag":true,"nothing":null})");
    require(object.find("text")->string() == std::string("\ufeffusing café") + std::string(1, '\0'), "JSON must preserve leading BOM and embedded NUL");
    require(object.find("flag")->boolean(), "JSON boolean");
    require(object.find("nothing")->is_null(), "JSON null");
    require(object.find("missing") == nullptr, "JSON absent field");
    require(object.find("ids")->array().at(2).unsigned_integer() == 4294967295ULL, "JSON uint32 maximum");
    require(tokspur::parse_json("18446744073709551615").unsigned_integer() == uint64_t(-1), "JSON uint64 maximum");
    require(tokspur::parse_json(object.dump()).dump() == object.dump(), "JSON stable dump/parse");
    auto owned = object;
    const auto* entries = owned.object().data();
    auto fields = std::move(owned).take_object();
    require(fields.data() == entries && tokspur::Json(std::move(fields)).dump() == object.dump(), "taking a JSON object must transfer its entries in order");
    rejected([] { static_cast<void>(tokspur::parse_json("[]").take_object()); });
    require(tokspur::parse_json(R"("\ud83e\udd89")").string() == "🦉", "JSON surrogate pair");
    require(tokspur::parse_json(R"("\"\\\/\b\f\n\r\t")").string() == "\"\\/\b\f\n\r\t", "JSON escapes");
    require(tokspur::parse_json(" \n [true, false, null, -1.25e+20] \t").dump() == "[true,false,null,-1.25e+20]", "JSON number lexeme and whitespace");
    for (const auto* bad : {"", " ", "{", "[", "[1,]", "{\"x\":1,}", "{x:1}", "01", "-", "1.", "1e", "+1", "NaN", "Infinity", "true false",
                            "\"\\x00\"", "\"\\uD800\"", "\"\\uDC00\"", "\"\\uD800\\u0000\"", "{\"x\":1,\"x\":2}", "{\"x\":1,\"\\u0078\":2}"}) {
        rejected([&] { static_cast<void>(tokspur::parse_json(bad)); });
    }
    for (const auto& bad : {std::string("\"\xc0\x80\"", 4), std::string("\"\xed\xa0\x80\"", 5), std::string("\"\n\"", 3)}) {
        rejected([&] { static_cast<void>(tokspur::parse_json(bad)); });
    }
    for (const auto* number : {"-0", "1.0", "1e2", "18446744073709551616", "-1", "null", "true", "\"1\""}) {
        rejected([&] { static_cast<void>(tokspur::parse_json(number).unsigned_integer()); });
    }
    rejected([&] { static_cast<void>(object.find("ids")->string()); });
    rejected([&] { static_cast<void>(object.find("text")->array()); });
    rejected([&] { static_cast<void>(tokspur::parse_json("[]").find("x")); });
    rejected([&] { static_cast<void>(tokspur::parse_json("[1,2]", {1024, 2, 4})); });
    rejected([&] { static_cast<void>(tokspur::parse_json("[[1]]", {1024, 20, 1})); });
    rejected([&] { static_cast<void>(tokspur::parse_json("null", {3, 20, 1})); });
    rejected([&] { static_cast<void>(object.dump(3)); });
    rejected([&] { static_cast<void>(tokspur::Json(tokspur::Json::Object{{"x", tokspur::Json()}, {"x", tokspur::Json()}}).dump()); });
    rejected([&] { static_cast<void>(tokspur::Json(std::string("\x80", 1)).dump()); });
}

void array_numbers() {
    // Cross both sides of the compact representation, including a copy.
    const std::string words[] = {"0", "1", "10", "101", "248319", "999999999", "1000000000",
                                 "18446744073709551615", "1.00", "1e0", "0.2", "-0"};
    std::string input = "[";
    for (const auto& word : words) {
        if (input.size() > 1) input += ',';
        input += word;
    }
    input += ']';
    const auto parsed = tokspur::parse_json(input);
    const auto copy = parsed;
    require(copy.dump() == input, "mixed integer spellings survive a copy");
    for (size_t i = 0; i < std::size(words); ++i) {
        const auto& entry = copy.array().at(i);
        require(entry.kind() == tokspur::Json::Kind::number && entry.number_lexeme() == words[i],
                "array number kind and spelling");
        if (i < 8) require(entry.unsigned_integer() == tokspur::parse_json(words[i]).unsigned_integer(),
                           "array and scalar unsigned integers differ");
        else rejected([&] { static_cast<void>(entry.unsigned_integer()); });
    }
    for (auto text : {"[01]", "[00,1]", "[0e]", "[1.]", "[3a]", "[1,2", "[123456789e-]"})
        rejected([&] { tokspur::parse_json(text); });
}

void long_arrays() {
    std::string prefix = "[";
    for (size_t i = 0; i < 4096; ++i) prefix += "248319,";
    std::string ids = prefix;
    for (size_t i = 0; i < 4096; ++i) ids += "0,";
    ids += "7]";
    const tokspur::JsonLimits exact{ids.size(), 8194, 1};
    const auto parsed = tokspur::parse_json(ids, exact);
    require(parsed.array().size() == 8193 && parsed.dump() == ids, "long token array round trip");
    rejected([&] { tokspur::parse_json(ids, {ids.size(), 8193, 1}); });
    rejected([&] { tokspur::parse_json(ids, {ids.size() - 1, 8194, 1}); });
    rejected([&] { tokspur::parse_json(ids, {ids.size(), 8194, 0}); });
    rejected([&] { tokspur::parse_json(prefix + "[1]]", {ids.size(), 8194, 1}); });
    for (auto suffix : {"00]", "1e+]", "23,]", ",1]", "4.", "2", ""})
        rejected([&] { tokspur::parse_json(prefix + suffix); });
    const std::string mixed = "3.500,4e+1,-6,[0],true,null]";
    require(tokspur::parse_json(prefix + mixed).dump() == prefix + mixed, "mixed array lexemes");
    require(tokspur::parse_json(prefix + " 7, 8 ]").dump() == prefix + "7,8]", "array spaces");
}

void generated() {
    std::mt19937 random(0x6a736f6e);
    for (size_t run = 0; run < 5000; ++run) {
        std::string text;
        for (size_t i = 0, count = random() % 100; i < count; ++i) {
            auto point = random() % 0x110000;
            if (point >= 0xd800 && point <= 0xdfff) point = 0;
            text += tokspur::scalar_utf8(point);
        }
        const auto value = tokspur::Json(tokspur::Json::Object{{"text", tokspur::Json(text)}, {"id", tokspur::Json::integer(random())}});
        const auto decoded = tokspur::parse_json(value.dump());
        require(decoded.find("text")->string() == text, "generated JSON Unicode round trip");
        require(decoded.dump() == value.dump(), "generated JSON structural round trip");
    }
}
} // namespace

int main() {
    try {
        basics();
        array_numbers();
        long_arrays();
        generated();
        std::cout << "Owned JSON checks passed: " << checks << '\n';
    } catch (const std::exception& error) {
        std::cerr << "Owned JSON check failed: " << error.what() << '\n';
        return 1;
    }
}
