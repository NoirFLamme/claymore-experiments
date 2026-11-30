#include <MnBase/Geometry/GeometrySampler.h>
#include <MnBase/Math/Vec.h>
#include <MnSystem/Cuda/Cuda.h>
#include <MnSystem/IO/IO.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <MnSystem/IO/ParticleIO.hpp>

#include "mgsp_benchmark.cuh"
#include "partition_domain.h"

// dragon_particles.bin, 775196
// cube256_2.bin, 1048576
// two_dragons.bin, 388950

constexpr size_t DRAGON_PARTICLES_SIZE = 775196;
constexpr size_t CUBE_256_2_SIZE	   = 1048576;
constexpr size_t TWO_DRAGONS_SIZE	   = 388950;

constexpr size_t SCENARIO = 3;

decltype(auto) load_model(std::size_t particle_counts, const std::string& filename) {
	std::vector<std::array<float, mn::config::NUM_DIMENSIONS>> rawpos(particle_counts);
	auto addr_str = std::string(AssetDirPath) + "MpmParticles/";
	FILE* f;
	f = std::fopen((addr_str + filename).c_str(), "rb");
	if (f == nullptr) {
    		std::perror((addr_str + filename).c_str());
    		std::exit(EXIT_FAILURE);
	}
	std::fread(rawpos.data(), sizeof(float), rawpos.size() * mn::config::NUM_DIMENSIONS, f);
	std::fclose(f);
	return rawpos;
}

//NOLINTBEGIN(readability-magic-numbers) Numbers are scenario parameters
// load from analytic levelset
// init models
void init_models(std::array<std::vector<std::array<float, mn::config::NUM_DIMENSIONS>>, mn::config::G_DEVICE_COUNT>& models, int opt = 0) {
	(void) DRAGON_PARTICLES_SIZE;
	(void) CUBE_256_2_SIZE;
	(void) TWO_DRAGONS_SIZE;
	switch(opt) {
		case 0:
			models[0] = load_model(DRAGON_PARTICLES_SIZE, "dragon_particles.bin");
			models[1] = read_sdf(std::string {"two_dragons.sdf"}, 8.f, mn::config::G_DX, mn::vec<float, mn::config::NUM_DIMENSIONS> {0.5f, 0.5f, 0.5f}, mn::vec<float, mn::config::NUM_DIMENSIONS> {0.2f, 0.2f, 0.2f});
			break;
		case 1:
			models[0] = load_model(DRAGON_PARTICLES_SIZE, "dragon_particles.bin");
			models[1] = load_model(DRAGON_PARTICLES_SIZE, "dragon_particles.bin");
			for(auto& pt: models[1]) {
				pt[1] -= 0.3f;
			}
			break;
		case 2: {
			constexpr auto LEN		   = 54;
			constexpr auto STRIDE	   = 56;
			constexpr auto MODEL_COUNT = 1;
			for(int did = 0; did < mn::config::G_DEVICE_COUNT; ++did) {
				models[did].clear();
				std::vector<std::array<float, mn::config::NUM_DIMENSIONS>> model;
				for(int i = 0; i < MODEL_COUNT; ++i) {
					auto idx = (did * MODEL_COUNT + i);
					model	 = sample_uniform_box(mn::config::G_DX, mn::ivec3 {18 + ((idx & 1) != 0 ? STRIDE : 0), 18, 18}, mn::ivec3 {18 + ((idx & 1) != 0 ? STRIDE : 0) + LEN, 18 + LEN, 18 + LEN});
					models[did].insert(models[did].end(), model.begin(), model.end());
				}
			}
		} break;
		case 3: {
			constexpr auto LEN		   = 72;// 54;
			constexpr auto STRIDE	   = (mn::config::G_DOMAIN_SIZE / 2);
			constexpr auto MODEL_COUNT = 1;
			for(int did = 0; did < mn::config::G_DEVICE_COUNT; ++did) {
				models[did].clear();
				std::vector<std::array<float, mn::config::NUM_DIMENSIONS>> model;
				for(int i = 0; i < MODEL_COUNT; ++i) {
					auto idx = (did * MODEL_COUNT + i);
					model	 = sample_uniform_box(mn::config::G_DX, mn::ivec3 {18 + ((idx & 1) != 0 ? STRIDE : 0), 18, 18 + ((idx & 2) != 0 ? STRIDE : 0)}, mn::ivec3 {18 + ((idx & 1) != 0 ? STRIDE : 0) + LEN, 18 + LEN / 3, 18 + ((idx & 2) != 0 ? STRIDE : 0) + LEN});
					models[did].insert(models[did].end(), model.begin(), model.end());
				}
			}
		} break;
		default:
			break;
	}
}
//NOLINTEND(readability-magic-numbers)

int main() {
    static_assert(mn::config::G_DEVICE_COUNT==2,"This experiment targets exactly two GPUs");
    int visible=0;mn::MgspStageGraph::check(cudaGetDeviceCount(&visible),"device count");
    if(visible!=2) {std::fprintf(stderr,"MGSP needs exactly 2 visible GPUs, got %d\n",visible);return 2;}
    mn::Cuda::startup();

	std::array<std::vector<std::array<float, mn::config::NUM_DIMENSIONS>>, mn::config::G_DEVICE_COUNT> models;

	auto benchmark = std::make_unique<mn::MgspBenchmark>();
	/// init
    const int interface_scene=mn::mgsp_env_int("MGSP_BENCH_INTERFACE",1,0,1);
    const int dense = mn::mgsp_env_int("MGSP_DENSE_BUCKET_SCENE",0,0,1);
    const int hotspot = mn::mgsp_env_int("MGSP_BUCKET_HOTSPOT",0,0,1);
    if(interface_scene) {
        // Adjacent half boxes overlap in grid support across x=132 cells.
        for(int did=0;did<2;++did) {
            const int first_x=116+did*16;
            models[did]=mn::sample_uniform_box(mn::config::G_DX,
                mn::ivec3{first_x,32,112},mn::ivec3{first_x+16,56,136});
            if (hotspot) {
                // Add 160 colocated samples in an interior cell, on each GPU.
                // This is an occupancy stress test, not a physical benchmark.
                const auto anchor = models[did].at(((8 * 24 + 12) * 24 + 12) * 8);
                models[did].insert(models[did].end(), 160, anchor);
            }
            // Synthetic occupancy stress: compress in Y/Z while retaining
            // all particles and leaving the cross-device X geometry unchanged.
            if (dense) {
                const float y_center = 43.5f * mn::config::G_DX;
                const float z_center = 123.5f * mn::config::G_DX;
                for (auto& p : models[did]) {
                    p[1] = y_center + 0.5f * (p[1] - y_center);
                    p[2] = z_center + 0.5f * (p[2] - z_center);
                }
            }
        }
    } else init_models(models,SCENARIO);
    if (hotspot) {
        if (!interface_scene || dense) {
            std::fprintf(stderr, "Hotspot requires the uncompressed interface scene.\n");
            return 3;
        }
        for (int did=0; did<2; ++did) {
            std::map<std::array<long, 3>, int> counts;
            int peak = 0;
            for (const auto& p : models[did]) {
                const std::array<long, 3> cell {std::lround(p[0]/mn::config::G_DX)-2,
                                                std::lround(p[1]/mn::config::G_DX)-2,
                                                std::lround(p[2]/mn::config::G_DX)-2};
                const int n = ++counts[cell];
                if (n > peak) peak = n;
            }
            std::printf("MGSP_HOTSPOT_INPUT device=%d peak_cell=%d legacy_limit=%d\n",
                        did, peak, mn::config::G_MAX_PARTICLES_IN_CELL);
            if (peak <= mn::config::G_MAX_PARTICLES_IN_CELL) return 3;
        }
        if (!benchmark->pooled_indices) {
            std::fprintf(stderr, "MGSP_HOTSPOT_REJECT: input exceeds legacy per-cell capacity\n");
            return 4;
        }
    }
    std::printf("MGSP_BENCH_CONFIG devices=2 graphs=%d interface=%d frames=%d fps=%llu dt=%.9g threads=128\n",
        benchmark->use_cuda_graphs?1:0,interface_scene,benchmark->bench_frames,
        static_cast<unsigned long long>(benchmark->fps),benchmark->dt_default);

	for(int did = 0; did < mn::config::G_DEVICE_COUNT; ++did) {
        if(models[did].empty()) {std::fprintf(stderr,"Empty MGSP model on GPU %d\n",did);return 3;}
        benchmark->init_model(did,models[did]);
	}
	// benchmark->init_boundary("candy_base");

    auto synchronize_all=[]() {
        for(int did=0;did<2;++did) {mn::MgspStageGraph::check(cudaSetDevice(did),"select for timing");mn::MgspStageGraph::check(cudaDeviceSynchronize(),"timing boundary");}
    };
    synchronize_all();const auto loop_start=std::chrono::steady_clock::now();
    benchmark->main_loop();
    synchronize_all();const auto loop_end=std::chrono::steady_clock::now();
    const double loop_ms=std::chrono::duration<double,std::milli>(loop_end-loop_start).count();
    std::printf("MGSP_BENCH_LOOP_MS %.9f\nMGSP_BENCH_STEPS %llu\n",loop_ms,static_cast<unsigned long long>(benchmark->cur_step));
    benchmark->print_graph_stats();
    benchmark->finish_graphs();
    benchmark->finish_scan_workspaces();
	///
	mn::IO::flush();
	benchmark.reset();
	///
	mn::Cuda::shutdown();
	return 0;
}
