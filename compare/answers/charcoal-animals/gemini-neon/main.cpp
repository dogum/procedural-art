#include "charcoal_engine.hpp"
#include "scene_dog.hpp"
#include "scene_frog.hpp"
#include "scene_crow.hpp"

#include <chrono>
#include <cstdio>
#include <string>

int main(int argc, char** argv) {
    std::string target = (argc > 1) ? std::string(argv[1]) : "all";
    std::string outDir = (argc > 2) ? std::string(argv[2]) : ".";

    auto runOne = [&](const std::string& name, auto fn) {
        auto t0 = std::chrono::high_resolution_clock::now();
        std::string path = outDir + "/" + name;
        fn(path);
        auto t1 = std::chrono::high_resolution_clock::now();
        double sec = std::chrono::duration<double>(t1 - t0).count();
        std::printf("Rendered %s in %.2f s\n", path.c_str(), sec);
        std::fflush(stdout);
    };

    auto totalStart = std::chrono::high_resolution_clock::now();
    if (target == "all" || target == "dog") {
        runOne("charcoal-dog.png", charcoal::renderDogScene);
    }
    if (target == "all" || target == "frog") {
        runOne("charcoal-frog.png", charcoal::renderFrogScene);
    }
    if (target == "all" || target == "crow") {
        runOne("charcoal-crow.png", charcoal::renderCrowScene);
    }
    auto totalEnd = std::chrono::high_resolution_clock::now();
    double totalSec = std::chrono::duration<double>(totalEnd - totalStart).count();
    std::printf("Total render time: %.2f s\n", totalSec);
    return 0;
}
