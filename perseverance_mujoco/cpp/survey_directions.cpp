#include <array>
#include <iostream>
#include <string>

int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: survey_directions N|S|E|W\n";
        return 1;
    }

    const std::string direction = argv[1];

    const std::array<std::string, 3> sectors =
        direction == "N" ? std::array<std::string, 3>{"N", "NW", "NE"} :
        direction == "S" ? std::array<std::string, 3>{"S", "SE", "SW"} :
        direction == "E" ? std::array<std::string, 3>{"E", "NE", "SE"} :
        direction == "W" ? std::array<std::string, 3>{"W", "NW", "SW"} :
                           std::array<std::string, 3>{"", "", ""};

    if (sectors[0].empty()) {
        std::cerr << "Invalid direction. Use N, S, E, or W.\n";
        return 1;
    }

    for (const auto& sector : sectors)
        std::cout << sector << '\n';

    return 0;
}
