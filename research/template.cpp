// CPU check against NInfer-all 03df1d0. Run in its source directory.
// Each line contains a Pi read-only fixture and the pieces predicted by turni.py.
#include "text/jinja.h"
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

using Json = nlohmann::ordered_json;

int main() {
    std::ifstream file("tools/chat_templates/mistral5.jinja");
    if (!file) return 2;
    std::ostringstream source;
    source << file.rdbuf();
    ninfer::text::JinjaTemplate renderer(source.str(), "mistral5");
    const std::map<int, std::string> markers{
        {1, "<s>"}, {2, "</s>"}, {3, "[INST]"}, {4, "[/INST]"},
        {5, "[AVAILABLE_TOOLS]"}, {6, "[/AVAILABLE_TOOLS]"},
        {7, "[TOOL_RESULTS]"}, {8, "[/TOOL_RESULTS]"}, {9, "[TOOL_CALLS]"},
        {17, "[SYSTEM_PROMPT]"}, {18, "[/SYSTEM_PROMPT]"}, {32, "[ARGS]"},
        {34, "[THINK]"}, {35, "[/THINK]"}, {36, "[MODEL_SETTINGS]"}, {37, "[/MODEL_SETTINGS]"}};
    std::string line;
    std::size_t count = 0;
    while (std::getline(std::cin, line)) {
        auto row = Json::parse(line);
        auto& body = row.at(0);
        // Text-only content and JSON call arguments as seen by the template.
        for (auto& m : body.at("messages")) {
            auto& content = m.at("content");
            if (content.is_null()) content = "";
            if (content.is_array()) {
                std::string text;
                for (auto& part : content) text += part.at("text").get<std::string>();
                content = text;
            }
            if (m.contains("tool_calls")) {
                for (auto& call : m.at("tool_calls")) {
                    auto& args = call.at("function").at("arguments");
                    args = Json::parse(args.get<std::string>());
                }
            }
        }
        std::string expected;
        for (const auto& p : row.at(1)) {
            expected += p.is_string() ? p.get<std::string>() : markers.at(p.get<int>());
        }
        ++count;
        if (renderer.render(body).text != expected) {
            std::cerr << "Mismatch on line " << count << '\n';
            return 1;
        }
    }
    std::cout << count << '\n';
    return !(count && std::cin.eof());
}
