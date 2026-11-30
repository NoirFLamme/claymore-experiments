#ifndef MGSP_BENCHMARK_CUH
#define MGSP_BENCHMARK_CUH
#include <MnBase/Concurrency/Concurrency.h>
#include <MnBase/Meta/ControlFlow.h>
#include <MnBase/Meta/TupleMeta.h>
#include <MnSystem/Cuda/Cuda.h>
#include <MnSystem/IO/IO.h>
#include <fmt/color.h>
#include <fmt/core.h>

#include <MnBase/Profile/CppTimers.hpp>
#include <MnBase/Profile/CudaTimers.cuh>
#include <MnSystem/IO/ParticleIO.hpp>
#include <array>
#include <map>
#include <utility>
#include <cstdio>
#include <cstdlib>
#include <cub/device/device_scan.cuh>
#include <string>
#include <vector>

#include "boundary_condition.cuh"
#include "grid_buffer.cuh"
#include "halo_buffer.cuh"
#include "halo_kernels.cuh"
#include "hash_table.cuh"
#include "mgmpm_kernels.cuh"
#include "particle_buffer.cuh"
#include "settings.h"
#include "mgsp_stage_graph.cuh"
#include <cmath>
#include <cstdint>

namespace mn {

struct MgspBenchmark {
	static constexpr float DEFAULT_DT = 1e-4;
	static constexpr int DEFAULT_FPS  = 24;

	static constexpr size_t BIN_COUNT = 2;

	using streamIdx		 = Cuda::StreamIndex;
	using eventIdx		 = Cuda::EventIndex;
	using host_allocator = HeapAllocator;

	struct DeviceAllocator {			   // hide the global one
		void* allocate(std::size_t bytes) {//NOLINT(readability-convert-member-functions-to-static) Method is designed to be a non-static class member
			void* ret = nullptr;
			check_cuda_errors(cudaMalloc(&ret, bytes));
			return ret;
		}

		void deallocate(void* p, std::size_t size) {//NOLINT(readability-convert-member-functions-to-static) Method is designed to be a non-static class member
			(void) size;
			check_cuda_errors(cudaFree(p));
		}
	};

	struct TempAllocator {
		int did;

		explicit TempAllocator(int did)
			: did {did} {}

		void* allocate(std::size_t bytes) {//NOLINT(readability-convert-member-functions-to-static) Method is designed to be a non-static class member
			return Cuda::ref_cuda_context(did).borrow(bytes);
		}

		void deallocate(void* p, std::size_t size) {//NOLINT(readability-convert-member-functions-to-static) Method is designed to be a non-static class member
			(void) p;
			(void) size;
		}
	};

	struct Intermediates {
        void* scan_workspace = nullptr;
        std::size_t scan_workspace_bytes = 0;
        unsigned scan_calls = 0, scan_allocations = 0, scan_verified = 0;
        int* partition_readbacks = nullptr; // Two pinned host slots per worker.
        unsigned bounded_updates = 0, early_waits = 0, bounded_fallbacks = 0;
        uint64_t active_blocks_total = 0, launched_blocks_total = 0;
		void* base;

		int* d_tmp;
		int* active_block_marks;
		int* destinations;
		int* sources;
		int* bin_sizes;
		float* d_max_vel;
		//NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic) Current c++ version does not yet support std::span
		void alloc(size_t max_block_count) {
			//NOLINTBEGIN(readability-magic-numbers) Magic numbers are variable count
			check_cuda_errors(cudaMalloc(&base, sizeof(int) * (max_block_count * 5 + 1)));

			d_tmp			   = static_cast<int*>(base);
			active_block_marks = static_cast<int*>(static_cast<void*>(static_cast<char*>(base) + sizeof(int) * max_block_count));
			destinations	   = static_cast<int*>(static_cast<void*>(static_cast<char*>(base) + sizeof(int) * max_block_count * 2));
			sources			   = static_cast<int*>(static_cast<void*>(static_cast<char*>(base) + sizeof(int) * max_block_count * 3));
			bin_sizes		   = static_cast<int*>(static_cast<void*>(static_cast<char*>(base) + sizeof(int) * max_block_count * 4));
			d_max_vel		   = static_cast<float*>(static_cast<void*>(static_cast<char*>(base) + sizeof(int) * max_block_count * 5));
			//NOLINTEND(readability-magic-numbers)
		}
		//NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic)
		void dealloc() const {
			cudaDeviceSynchronize();
			check_cuda_errors(cudaFree(base));
		}
		void resize(size_t max_block_count) {
			dealloc();
			alloc(max_block_count);
		}
	};

	///
	/// animation runtime settings
	float dt;
	float next_dt;
	float dt_default;
	float cur_time;
	float max_vel;
	uint64_t cur_frame;
	uint64_t cur_step;
	uint64_t fps;
	/// data on device, double buffering
	std::vector<optional<SignedDistanceGrid>> collision_objs;
	std::array<std::vector<GridBuffer>, BIN_COUNT> grid_blocks;
	std::array<std::vector<particle_buffer_t>, BIN_COUNT> particle_bins;
	std::array<std::vector<Partition<1>>, BIN_COUNT> partitions;///< with halo info
	std::vector<HaloGridBlocks> input_halo_grid_blocks;
	std::vector<HaloGridBlocks> output_halo_grid_blocks;
	// std::vector<HaloParticleBlocks> inputHaloParticleBlocks,
	// outputHaloParticleBlocks;
	vec<ParticleArray, config::G_DEVICE_COUNT> particles;

	std::array<Intermediates, config::G_DEVICE_COUNT> tmps = {};

	// halo data
	vec<ivec3*, config::G_DEVICE_COUNT, config::G_DEVICE_COUNT> halo_block_ids;

	/// data on host
	static_assert(std::is_same_v<GridBufferDomain::index_type, int>, "block index type is not int");
	char rollid;
	std::array<std::size_t, config::G_DEVICE_COUNT> cur_num_active_blocks				  = {};
	std::array<std::size_t, config::G_DEVICE_COUNT> cur_num_active_bins					  = {};
	std::array<std::array<std::size_t, BIN_COUNT>, config::G_DEVICE_COUNT> checked_counts = {};
	vec<float, config::G_DEVICE_COUNT> max_vels;
	vec<int, config::G_DEVICE_COUNT> partition_block_count;
	vec<int, config::G_DEVICE_COUNT> nbcount;
	vec<int, config::G_DEVICE_COUNT> exterior_block_count;
	vec<int, config::G_DEVICE_COUNT> bincount;			  ///< num blocks
	vec<uint32_t, config::G_DEVICE_COUNT> particle_counts;///< num particles
	std::array<std::vector<float>, config::G_DEVICE_COUNT + 1> durations;
	std::array<std::vector<std::array<float, config::NUM_DIMENSIONS>>, config::G_DEVICE_COUNT> models;
	Instance<signed_distance_field_> host_data;

	/// control
	std::atomic_bool b_running;
	const int scan_mode = mgsp_env_int("MGSP_SCAN_MODE",0,0,2);
    // 0 = legacy staging; 1 = pinned exact grid; 2 = pinned bounded grid.
    const int partition_mode = mgsp_env_int("MGSP_PARTITION_MODE",0,0,2);
    const int initial_partition_blocks = mgsp_env_int(
        "MGSP_INITIAL_PARTITION_BLOCKS",config::G_MAX_ACTIVE_BLOCK,640,config::G_MAX_ACTIVE_BLOCK);
    const bool pooled_indices = mgsp_env_int("MGSP_POOLED_INDICES",0,0,1)!=0;
    const bool packed_buckets = mgsp_env_int("MGSP_PACKED_BUCKETS",0,0,1)!=0;
    const bool warp_pool_append = mgsp_env_int("MGSP_WARP_POOL_APPEND",0,0,1)!=0;
    const int bucket_audit_every = mgsp_env_int("MGSP_BUCKET_AUDIT_EVERY",0,0,1000000);
	const bool use_cuda_graphs = mgsp_env_int("MGSP_USE_CUDA_GRAPHS",0,0,1)!=0;
	const int bench_frames=mgsp_env_int("MGSP_BENCH_FRAMES",2,1,120);
	std::array<std::array<MgspStageGraph,2>,config::G_DEVICE_COUNT> prelude_graphs;
	std::array<std::array<MgspStageGraph,2>,config::G_DEVICE_COUNT> nonhalo_graphs;
	std::array<ThreadsafeQueue<std::function<void(int)>>, config::G_DEVICE_COUNT> jobs;
	std::array<std::thread, config::G_DEVICE_COUNT> ths;///< thread is not trivial
	std::mutex mut_slave;
	std::mutex mut_ctrl;
	std::condition_variable cv_slave;
	std::condition_variable cv_ctrl;
	std::atomic_uint idle_count {0};

	/// computations per substep
	std::vector<std::function<void(int)>> init_tasks;
	std::vector<std::function<void(int)>> loop_tasks;

	MgspBenchmark()
		: dt()
		, next_dt()
		, dt_default(mgsp_env_dt())
		, cur_time(0.f)
		, max_vel()
		, rollid(0)
		, cur_frame(0)
		, cur_step(0)
		, fps(mgsp_env_int("MGSP_BENCH_FPS",1200,1,2400))
		, host_data()
		, b_running(true) {
        if (packed_buckets && !pooled_indices) {
            fmt::print(stderr, "MGSP_PACKED_BUCKETS requires MGSP_POOLED_INDICES=1.\n");
            std::abort();
        }
        if (pooled_indices && use_cuda_graphs) {
            fmt::print(stderr, "MGSP_POOLED_INDICES requires streams for this prototype.\n");
            std::abort();
        }
        // data
		host_data = spawn<signed_distance_field_, orphan_signature>(host_allocator {});
		collision_objs.resize(config::G_DEVICE_COUNT);
		init_particles<0>();
		fmt::print(
			"{} -vs- {}\n",
			match(particle_bins[0][0])([&](auto& particle_buffer) {
				return particle_buffer.size;
			}),
			match(particle_bins[0][1])([&](auto& particle_buffer) {
				return particle_buffer.size;
			})
		);
		// tasks
		for(int did = 0; did < config::G_DEVICE_COUNT; ++did) {
			ths[did] = std::thread(
				[this](int did) {
					this->gpu_worker(did);
				},
				did
			);
		}
	}

	~MgspBenchmark() {
		auto is_empty = [this]() {
			for(int did = 0; did < config::G_DEVICE_COUNT; ++did) {
				if(!jobs[did].empty()) {
					return false;
				}
			}
			return true;
		};
		do {
			cv_slave.notify_all();
		} while(!is_empty());
		{ std::lock_guard<std::mutex> lock(mut_slave); b_running = false; }
		cv_slave.notify_all();
		for(auto& th: ths) {
			th.join();
		}
        for (int did=0; did<config::G_DEVICE_COUNT; ++did) {
            auto& pool = partitions[0][did];
            if (!pool.pool_written) continue;
            check_cuda_errors(cudaSetDevice(did));
            if (pool.index_pool) check_cuda_errors(cudaFree(pool.index_pool));
            if (pool.slotted_pool) check_cuda_errors(cudaFree(pool.slotted_pool));
            if (packed_buckets) {
                for (int r=0; r<BIN_COUNT; ++r) {
                    const auto& p = partitions[r][did];
                    check_cuda_errors(cudaFree(p.blockbuckets));
                    check_cuda_errors(cudaFree(p.bucket_offsets));
                    check_cuda_errors(cudaFree(p.packed_counts));
                }
            }
            check_cuda_errors(cudaFree(pool.pool_written));
        }
        for (auto& scratch : tmps) {
            if (scratch.partition_readbacks != nullptr) {
                check_cuda_errors(cudaFreeHost(scratch.partition_readbacks));
                scratch.partition_readbacks = nullptr;
            }
        }
	}

	//TODO: Maybe implement?
	MgspBenchmark(MgspBenchmark& other)				= delete;
	MgspBenchmark(MgspBenchmark&& other)			= delete;
	MgspBenchmark& operator=(MgspBenchmark& other)	= delete;
	MgspBenchmark& operator=(MgspBenchmark&& other) = delete;

	template<std::size_t I>
	void init_particles() {
		auto& cu_dev = Cuda::ref_cuda_context(I);
		cu_dev.set_context();
		tmps[I].alloc(initial_partition_blocks);
        if (partition_mode != 0) {
            check_cuda_errors(cudaMallocHost(reinterpret_cast<void**>(&tmps[I].partition_readbacks),
                                             2 * sizeof(int)));
        }
		for(int copyid = 0; copyid < BIN_COUNT; copyid++) {
			grid_blocks[copyid].emplace_back(DeviceAllocator {});
			particle_bins[copyid].emplace_back(ParticleBuffer<config::get_material_type(I)> {DeviceAllocator {}});
			partitions[copyid].emplace_back(DeviceAllocator {}, initial_partition_blocks, pooled_indices, packed_buckets);
		}
		cu_dev.syncStream<streamIdx::COMPUTE>();
		input_halo_grid_blocks.emplace_back(config::G_DEVICE_COUNT);
		output_halo_grid_blocks.emplace_back(config::G_DEVICE_COUNT);
		particles[I]			 = static_cast<ParticleArray>(spawn<particle_array_, orphan_signature>(DeviceAllocator {}));
		checked_counts[I][0]	 = 0;
		checked_counts[I][1]	 = 0;
		cur_num_active_blocks[I] = initial_partition_blocks;
		cur_num_active_bins[I]	 = config::G_MAX_PARTICLE_BIN;
		/// tail-recursion optimization
		if constexpr(I + 1 < config::G_DEVICE_COUNT) {
			init_particles<I + 1>();
		}
	}

	void init_model(int devid, const std::vector<std::array<float, config::NUM_DIMENSIONS>>& model) {
		auto& cu_dev = Cuda::ref_cuda_context(devid);
		cu_dev.set_context();
        particle_counts[devid] = model.size();
        if (pooled_indices) {
            auto& a = partitions[0][devid];
            auto& b = partitions[1][devid];
            a.warp_pool_append = b.warp_pool_append = warp_pool_append;
            fmt::print("MGSP_POOL_APPEND_MODE device={} warp={} packed={}\n",
                       devid, warp_pool_append ? 1 : 0, packed_buckets ? 1 : 0);
            if (a.pool_written || model.empty() || model.size() > config::G_MAX_PARTICLE_NUM) std::abort();
            if (packed_buckets) {
                a.slotted_pool = b.slotted_pool = static_cast<MgspSlottedRecord*>(
                    DeviceAllocator{}.allocate(sizeof(MgspSlottedRecord) * model.size()));
                a.blockbuckets = static_cast<int*>(DeviceAllocator{}.allocate(sizeof(int) * model.size()));
                b.blockbuckets = static_cast<int*>(DeviceAllocator{}.allocate(sizeof(int) * model.size()));
            } else {
                a.index_pool = b.index_pool = static_cast<MgspBucketRecord*>(
                    DeviceAllocator{}.allocate(sizeof(MgspBucketRecord) * model.size()));
            }
            a.pool_written = b.pool_written = static_cast<int*>(DeviceAllocator{}.allocate(sizeof(int)));
            a.index_pool_capacity = b.index_pool_capacity = static_cast<int>(model.size());
        }
		fmt::print("init model[{}] with {} particles\n", devid, particle_counts[devid]);
		cudaMemcpyAsync(static_cast<void*>(&particles[devid].val_1d(_0, 0)), model.data(), sizeof(std::array<float, config::NUM_DIMENSIONS>) * model.size(), cudaMemcpyDefault, cu_dev.stream_compute());
		cu_dev.syncStream<streamIdx::COMPUTE>();

		std::string fn = std::string {"model"} + "_dev[" + std::to_string(devid) + "]_frame[0].bgeo";
		IO::insert_job([fn, model]() {
			write_partio<float, config::NUM_DIMENSIONS>(fn, model);
		});
		IO::flush();
	}

	//TODO: Check magic numbers and replace by constants
	//NOLINTBEGIN(readability-magic-numbers)
	void init_boundary(const std::string& fn) {
		init_from_signed_distance_file(fn, vec<std::size_t, config::NUM_DIMENSIONS> {static_cast<size_t>(1024), static_cast<size_t>(1024), static_cast<size_t>(512)}, host_data);
		for(int did = 0; did < config::G_DEVICE_COUNT; ++did) {
			auto& cu_dev = Cuda::ref_cuda_context(did);
			cu_dev.set_context();
			collision_objs[did] = SignedDistanceGrid {DeviceAllocator {}};
			collision_objs[did]->init(host_data, cu_dev.stream_compute());
			cu_dev.syncStream<streamIdx::COMPUTE>();
		}
	}
	//NOLINTEND(readability-magic-numbers)

    template<typename CudaContext>
    void exclusive_scan(int count, const int* in, int* out, CudaContext& cu_dev) {
        auto stream = static_cast<cudaStream_t>(cu_dev.stream_compute());
        auto& scratch = tmps[cu_dev.get_dev_id()];
        ++scratch.scan_calls;
        auto run_thrust = [&]() {
            auto policy = thrust::cuda::par.on(stream);
            thrust::exclusive_scan(policy, get_device_ptr(in), get_device_ptr(in) + count,
                                   get_device_ptr(out));
        };
        if (scan_mode == 0) {
            run_thrust();
            return;
        }

        // Both scans on each GPU are ordered on the same compute stream.
        std::size_t bytes = 0;
        check_cuda_errors(cub::DeviceScan::ExclusiveSum(nullptr, bytes, in, out, count, stream));
        if (scratch.scan_workspace == nullptr || bytes > scratch.scan_workspace_bytes) {
            if (scratch.scan_workspace != nullptr) {
                check_cuda_errors(cudaStreamSynchronize(stream));
                check_cuda_errors(cudaFree(scratch.scan_workspace));
            }
            scratch.scan_workspace_bytes = bytes ? bytes : 1;
            check_cuda_errors(cudaMalloc(&scratch.scan_workspace, scratch.scan_workspace_bytes));
            ++scratch.scan_allocations;
        }

        // Verification is a separate, untimed comparison of the actual integer outputs.
        std::vector<int> reference;
        if (scan_mode == 2) {
            reference.resize(count);
            run_thrust();
            check_cuda_errors(cudaMemcpyAsync(reference.data(), out, count * sizeof(int),
                                               cudaMemcpyDeviceToHost, stream));
            check_cuda_errors(cudaStreamSynchronize(stream));
        }
        auto capacity = scratch.scan_workspace_bytes;
        check_cuda_errors(cub::DeviceScan::ExclusiveSum(scratch.scan_workspace, capacity,
                                                         in, out, count, stream));
        if (scan_mode == 2) {
            std::vector<int> observed(count);
            check_cuda_errors(cudaMemcpyAsync(observed.data(), out, count * sizeof(int),
                                               cudaMemcpyDeviceToHost, stream));
            check_cuda_errors(cudaStreamSynchronize(stream));
            if (reference != observed) {
                fmt::print(stderr, "MGSP_SCAN_MISMATCH device={} count={}\n", cu_dev.get_dev_id(), count);
                std::abort();
            }
            ++scratch.scan_verified;
        }
    }

    template<typename CudaContext>
    void build_buckets(Partition<1>& source, Partition<1>& payload_owner, int candidates,
                       CudaContext& cu_dev) {
        if (!packed_buckets) {
            source.build_particle_buckets(cu_dev, candidates);
            return;
        }
        if (candidates <= 0 || candidates >= source.capacity ||
            source.index_pool_capacity != payload_owner.index_pool_capacity) {
            fmt::print(stderr, "MGSP_PACKED_INVALID_CAPACITY\n");
            std::abort();
        }
        const int n = source.index_pool_capacity;
        // Include the zero sentinel so the GPU can check the total without a host wait.
        exclusive_scan(candidates + 1, source.packed_counts, source.bucket_offsets, cu_dev);
        cu_dev.compute_launch({(n + 255) / 256, 256}, mgsp_scatter_slotted, n, candidates,
            static_cast<const int*>(source.pool_written),
            static_cast<const MgspSlottedRecord*>(source.slotted_pool),
            static_cast<const int*>(source.packed_counts),
            static_cast<const int*>(source.bucket_offsets), payload_owner.blockbuckets);
        // G2P2G has finished reading old counts. Publish the new counts for compaction.
        std::swap(source.particle_bucket_sizes, source.packed_counts);
    }

    void finish_scan_workspaces() {
        issue([this](int did) {
            auto& scratch = tmps[did];
            fmt::print("MGSP_SCAN_STATS device={} mode={} calls={} allocations={} bytes={} verified={}\n",
                       did, scan_mode, scratch.scan_calls, scratch.scan_allocations,
                       scratch.scan_workspace_bytes, scratch.scan_verified);
            if (partition_mode != 0) {
                fmt::print("MGSP_PARTITION_STATS device={} mode={} bounded_updates={} early_waits={} fallback={} active_blocks={} launched_blocks={}\n",
                           did, partition_mode, scratch.bounded_updates, scratch.early_waits,
                           scratch.bounded_fallbacks, scratch.active_blocks_total, scratch.launched_blocks_total);
            }
            if (scratch.scan_workspace != nullptr) {
                check_cuda_errors(cudaStreamSynchronize(Cuda::ref_cuda_context(did).stream_compute()));
                check_cuda_errors(cudaFree(scratch.scan_workspace));
                scratch.scan_workspace = nullptr;
            }
        });
        sync();
    }

	float get_mass(int did) {
		return match(particle_bins[rollid][did])([&](const auto& particle_buffer) {
			return particle_buffer.mass;
		});
	}

	void reset_device_graphs(int did) {
        for(int orientation=0;orientation<2;++orientation) {
            prelude_graphs[did][orientation].reset();
            nonhalo_graphs[did][orientation].reset();
        }
    }
    void finish_graphs() {
        issue([this](int did) { reset_device_graphs(did); });
        sync();
    }
    void print_graph_stats() const {
        for(int did=0;did<config::G_DEVICE_COUNT;++did) {
            unsigned long long pre=0, non=0, builds=0, updates=0;double setup=0;
            for(int o=0;o<2;++o) {
                pre+=prelude_graphs[did][o].launches();non+=nonhalo_graphs[did][o].launches();
                builds+=prelude_graphs[did][o].builds()+nonhalo_graphs[did][o].builds();
                updates+=prelude_graphs[did][o].updates()+nonhalo_graphs[did][o].updates();
                setup+=prelude_graphs[did][o].setup_ms()+nonhalo_graphs[did][o].setup_ms();
            }
            fmt::print("MGSP_GRAPH_STATS device={} enabled={} builds={} prelude_launches={} nonhalo_launches={} updates={} setup_ms={:.6f}\n",
                       did,use_cuda_graphs?1:0,builds,pre,non,updates,setup);
        }
    }
    template<typename Particle>
    void launch_g2p_stage(int did,bool prelude,const Particle particle_buffer) {
        auto& cu_dev=Cuda::ref_cuda_context(did);
        using P=std::decay_t<Particle>;
        auto next_particle=get<P>(particle_bins[rollid ^ 1][did]);
        auto prev=partitions[rollid ^ 1][did];auto partition=partitions[rollid][did];
        auto grid=grid_blocks[0][did];auto next_grid=grid_blocks[1][did];
        const int work=prelude?partition.h_count:partition_block_count[did];
        const ivec3* blocks=prelude?static_cast<const ivec3*>(partition.halo_blocks):nullptr;
        const int ngrid=nbcount[did];
        const std::size_t elements=std::size_t(exterior_block_count[did])*config::G_BLOCKVOLUME;
        if(!use_cuda_graphs) {
            if(prelude) {
                if(ngrid>0)grid_blocks[1][did].reset(ngrid,cu_dev);
                partition.reset_index_pool(cu_dev.stream_compute(), exterior_block_count[did]);
                if(elements)check_cuda_errors(cudaMemsetAsync(partition.cell_particle_counts,0,sizeof(int)*elements,cu_dev.stream_compute()));
            }
            if(work>0)cu_dev.compute_launch({work,128,(512*3*4)+(512*4*4)},g2p2g,dt,next_dt,blocks,particle_buffer,next_particle,prev,partition,grid,next_grid);
            return;
        }
        // The graph is owned by this worker/device/orientation; communication remains external.
        using Kernel=void(*)(float,float,const ivec3*,P,P,decltype(prev),decltype(partition),decltype(grid),decltype(next_grid));
        Kernel transfer=g2p2g<decltype(prev),decltype(grid)>;
        auto current_particle=particle_buffer;
        void* args[]={&dt,&next_dt,&blocks,&current_particle,&next_particle,&prev,&partition,&grid,&next_grid};
        cudaKernelNodeParams transfer_params{};
        transfer_params.func=reinterpret_cast<void*>(transfer);transfer_params.gridDim=dim3(work>0?work:1);
        transfer_params.blockDim=dim3(128);transfer_params.sharedMemBytes=(512*3*4)+(512*4*4);transfer_params.kernelParams=args;
        void* clear_args[]={&next_grid};cudaKernelNodeParams clear_params{};
        clear_params.func=reinterpret_cast<void*>(clear_grid<decltype(next_grid)>);
        clear_params.gridDim=dim3(ngrid>0?ngrid:1);clear_params.blockDim=dim3(config::G_BLOCKVOLUME);clear_params.kernelParams=clear_args;
        cudaMemsetParams reset_params{};reset_params.dst=partition.cell_particle_counts;
        reset_params.elementSize=sizeof(int);reset_params.width=elements;reset_params.height=1;
        if(prelude) {
            if(ngrid>0 || elements || work>0)prelude_graphs[did][rollid].launch(cu_dev.stream_compute(),ngrid>0?&clear_params:nullptr,elements?&reset_params:nullptr,work>0?&transfer_params:nullptr);
        } else if(work>0)nonhalo_graphs[did][rollid].launch(cu_dev.stream_compute(),nullptr,nullptr,&transfer_params);
    }

	void check_capacity(int did) {
		//TODO: Is that right? Maybe create extra parameter for this?
		//NOLINTBEGIN(readability-magic-numbers) Magic numbers are resize thresholds?
		if(exterior_block_count[did] > cur_num_active_blocks[did] * config::NUM_DIMENSIONS / 4 && checked_counts[did][0] == 0) {
			cur_num_active_blocks[did] = cur_num_active_blocks[did] * config::NUM_DIMENSIONS / 2;
			checked_counts[did][0]	   = 2;
			fmt::print("MGSP_CAPACITY_GROW device={} exterior={} target={}\n",
                       did, exterior_block_count[did], cur_num_active_blocks[did]);
		}
		if(bincount[did] > cur_num_active_bins[did] * config::NUM_DIMENSIONS / 4 && checked_counts[did][1] == 0) {
			cur_num_active_bins[did] = cur_num_active_bins[did] * config::NUM_DIMENSIONS / 2;
			checked_counts[did][1]	 = 2;
			fmt::print(fmt::emphasis::bold, "resizing bins {} -> {}\n", bincount[did], cur_num_active_bins[did]);
		}
		//NOLINTEND(readability-magic-numbers)
	}

	/// thread local ctrl flow
	void gpu_worker(int did) {
		auto wait = [did, this]() {
			std::unique_lock<std::mutex> lk {this->mut_slave};
			this->cv_slave.wait(lk, [did, this]() {
				return !this->b_running || !this->jobs[did].empty();
			});
		};
		auto signal = [this]() {
			std::unique_lock<std::mutex> lk {this->mut_ctrl};
			this->idle_count.fetch_add(1);
			lk.unlock();
			this->cv_ctrl.notify_one();
		};
		auto& cu_dev = Cuda::ref_cuda_context(did);
		cu_dev.set_context();
		fmt::print(fg(fmt::color::light_blue), "{}-th gpu worker operates on GPU {}\n", did, cu_dev.get_dev_id());
		while(this->b_running) {
			wait();
			auto job = this->jobs[did].try_pop();
			if(job) {
				(*job)(did);
			}
			signal();
		}
		fmt::print(fg(fmt::color::light_blue), "{}-th gpu worker exits\n", did);
	}

	void sync() {
		std::unique_lock<std::mutex> lk {mut_ctrl};
		cv_ctrl.wait(lk, [this]() {
			return this->idle_count == config::G_DEVICE_COUNT;
		});
		fmt::print(
			fmt::emphasis::bold,
			"-----------------------------------------------------------"
			"-----\n"
		);
	}

	void issue(const std::function<void(int)>& job) {
		std::unique_lock<std::mutex> lk {mut_slave};
		for(int did = 0; did < config::G_DEVICE_COUNT; ++did) {
			jobs[did].push(job);
		}
		idle_count = 0;
		lk.unlock();
		cv_slave.notify_all();
	}

	//FIXME: no signed integer bitwise operations! (rollid)
	//TODO: Check magic numbers and replace by constants
	//NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic, readability-magic-numbers) Current c++ version does not yet support std::span
	void main_loop() {
		/// initial
		const float initial_next_time = 1.0f / static_cast<float>(fps);
		dt							  = compute_dt(0.0f, cur_time, initial_next_time, dt_default);
		fmt::print(fmt::emphasis::bold, "{} --{}--> {}, defaultDt: {}\n", cur_time, dt, initial_next_time, dt_default);
		initial_setup();
		cur_time = dt;
		for(cur_frame = 1; cur_frame <= static_cast<uint64_t>(bench_frames); ++cur_frame) {
			const float next_time = static_cast<float>(cur_frame) / static_cast<float>(fps);
			for(; cur_time < next_time; cur_time += dt, cur_step++) {
				/// max grid vel
				issue([this](int did) {
					auto& cu_dev = Cuda::ref_cuda_context(did);
					/// check capacity
					check_capacity(did);
					if(use_cuda_graphs && (checked_counts[did][0] || checked_counts[did][1]))reset_device_graphs(did);
					float* d_max_vel = tmps[did].d_max_vel;
					CudaTimer timer {cu_dev.stream_compute()};
					timer.tick();
					check_cuda_errors(cudaMemsetAsync(d_max_vel, 0, sizeof(float), cu_dev.stream_compute()));
					if(collision_objs[did]) {
						cu_dev.compute_launch(
							{(nbcount[did] + config::G_NUM_GRID_BLOCKS_PER_CUDA_BLOCK - 1) / config::G_NUM_GRID_BLOCKS_PER_CUDA_BLOCK, config::G_NUM_WARPS_PER_CUDA_BLOCK * 32, config::G_NUM_WARPS_PER_CUDA_BLOCK},
							update_grid_velocity_query_max,
							static_cast<uint32_t>(nbcount[did]),
							// grid_blocks[0][did], partitions[rollid][did], dt, d_max_vel);
							grid_blocks[0][did],
							partitions[rollid][did],
							dt,
							static_cast<const SignedDistanceGrid>(*collision_objs[did]),
							d_max_vel
						);
					} else {
						cu_dev.compute_launch(
							{(nbcount[did] + config::G_NUM_GRID_BLOCKS_PER_CUDA_BLOCK - 1) / config::G_NUM_GRID_BLOCKS_PER_CUDA_BLOCK, config::G_NUM_WARPS_PER_CUDA_BLOCK * 32, config::G_NUM_WARPS_PER_CUDA_BLOCK},
							update_grid_velocity_query_max,
							static_cast<uint32_t>(nbcount[did]),
							// grid_blocks[0][did], partitions[rollid][did], dt, d_max_vel);
							grid_blocks[0][did],
							partitions[rollid][did],
							dt,
							d_max_vel
						);
					}
					check_cuda_errors(cudaMemcpyAsync(&max_vels[did], d_max_vel, sizeof(float), cudaMemcpyDefault, cu_dev.stream_compute()));
					timer.tock(fmt::format("GPU[{}] frame {} step {} grid_update_query", did, cur_frame, cur_step));
				});
				sync();

				/// host: compute maxvel & next dt
				float max_vel = 0.f;
				for(int did = 0; did < config::G_DEVICE_COUNT; ++did) {
					if(max_vels[did] > max_vel) {
						max_vel = max_vels[did];
					}
				}
				max_vel = std::sqrt(max_vel);
				next_dt = compute_dt(max_vel, cur_time, next_time, dt_default);
				fmt::print(fmt::emphasis::bold, "{} --{}--> {}, defaultDt: {}, max_vel: {}\n", cur_time, next_dt, next_time, dt_default, max_vel);

				/// g2p2g
				issue([this](int did) {
					auto& cu_dev = Cuda::ref_cuda_context(did);
					CudaTimer timer {cu_dev.stream_compute()};

					/// check capacity
					if(checked_counts[did][1] > 0) {
                        if(use_cuda_graphs)reset_device_graphs(did);
						match(particle_bins[rollid ^ 1][did])([this, &did](auto& particle_buffer) {
							particle_buffer.resize(DeviceAllocator {}, cur_num_active_bins[did]);
						});
						checked_counts[did][1]--;
					}

					timer.tick();
                    match(particle_bins[rollid][did])([this,&did](const auto& particle_buffer) {
                        launch_g2p_stage(did,true,particle_buffer);
                    });
					cu_dev.syncStream<streamIdx::COMPUTE>();
					timer.tock(fmt::format("GPU[{}] frame {} step {} halo_g2p2g", did, cur_frame, cur_step));
				});
				sync();

				collect_halo_grid_blocks();

				issue([this](int did) {
					auto& cu_dev = Cuda::ref_cuda_context(did);
					CudaTimer timer {cu_dev.stream_compute()};

					timer.tick();
                    match(particle_bins[rollid][did])([this,&did](const auto& particle_buffer) {
                        launch_g2p_stage(did,false,particle_buffer);
                    });
					timer.tock(fmt::format("GPU[{}] frame {} step {} non_halo_g2p2g", did, cur_frame, cur_step));
					if(checked_counts[did][0] > 0) {
                        if(use_cuda_graphs)reset_device_graphs(did);
						partitions[rollid ^ 1][did].resize_partition(DeviceAllocator {}, cur_num_active_blocks[did]);
						checked_counts[did][0]--;
					}
				});
				sync();

				reduce_halo_grid_blocks();

				issue([this, next_time](int did) {
					auto& cu_dev = Cuda::ref_cuda_context(did);
					CudaTimer timer {cu_dev.stream_compute()};
					timer.tick();
					/// mark particle blocks
					if (bucket_audit_every &&
                        (cur_step % bucket_audit_every == 0 || cur_time + dt >= next_time)) {
                        audit_bucket_occupancy(did, "step", partitions[rollid][did],
                                               exterior_block_count[did], cu_dev);
                    }
                    build_buckets(partitions[rollid][did], partitions[rollid ^ 1][did],
                                  exterior_block_count[did], cu_dev);

					int* active_block_marks = tmps[did].active_block_marks;
					int* destinations		= tmps[did].destinations;
					int* sources			= tmps[did].sources;
					check_cuda_errors(cudaMemsetAsync(active_block_marks, 0, sizeof(int) * nbcount[did], cu_dev.stream_compute()));
					/// mark grid blocks
					cu_dev.compute_launch({(nbcount[did] * config::G_BLOCKVOLUME + 127) / 128, 128}, mark_active_grid_blocks, static_cast<uint32_t>(nbcount[did]), grid_blocks[1][did], active_block_marks);
					cu_dev.compute_launch({(exterior_block_count[did] + 1 + 127) / 128, 128}, mark_active_particle_blocks, exterior_block_count[did] + 1, partitions[rollid][did].particle_bucket_sizes, sources);
					exclusive_scan(exterior_block_count[did] + 1, sources, destinations, cu_dev);
                    auto& next = partitions[rollid ^ 1][did];
                    auto& scratch = tmps[did];
                    const int exterior = exterior_block_count[did];
                    const auto stream = static_cast<cudaStream_t>(cu_dev.stream_compute());
                    // The compacted set is a subset of the exterior candidates.
                    // The padded offset output must have room for its sentinel.
                    const bool bounded = partition_mode == 2 && exterior > 0 && exterior < next.capacity;
                    if (partition_mode == 2 && !bounded) ++scratch.bounded_fallbacks;
                    int* host_active = scratch.partition_readbacks
                        ? scratch.partition_readbacks : &partition_block_count[did];
                    int* host_bins = scratch.partition_readbacks
                        ? scratch.partition_readbacks + 1 : &bincount[did];

                    check_cuda_errors(cudaMemcpyAsync(next.count, destinations + exterior,
                                                      sizeof(int), cudaMemcpyDeviceToDevice, stream));
                    if (!bounded) {
                        check_cuda_errors(cudaMemcpyAsync(host_active, destinations + exterior,
                                                          sizeof(int), cudaMemcpyDeviceToHost, stream));
                    }
                    cu_dev.compute_launch({(exterior + 255) / 256, 256}, exclusive_scan_inverse,
                                          exterior, static_cast<const int*>(destinations), sources);
                    next.reset_table(stream);

                    if (!bounded) {
                        cu_dev.syncStream<streamIdx::COMPUTE>();
                        partition_block_count[did] = *host_active;
                        if (partition_mode != 0) ++scratch.early_waits;
                    }
                    const int grid_blocks_to_launch = bounded ? exterior : partition_block_count[did];
                    const int* gpu_count = bounded ? next.count : nullptr;
                    cu_dev.compute_launch({grid_blocks_to_launch, 128}, update_partition,
                                          static_cast<uint32_t>(grid_blocks_to_launch),
                                          static_cast<const int*>(sources), partitions[rollid][did], next, gpu_count);

                    int* bin_sizes = scratch.bin_sizes;
                    const int scan_length = grid_blocks_to_launch + 1;
                    if (bounded) {
                        cu_dev.compute_launch({(scan_length + 127) / 128, 128},
                                              compute_bin_capacity_bounded, scan_length, gpu_count,
                                              static_cast<const int*>(next.particle_bucket_sizes), bin_sizes);
                    } else {
                        cu_dev.compute_launch({(scan_length + 127) / 128, 128}, compute_bin_capacity,
                                              scan_length, static_cast<const int*>(next.particle_bucket_sizes), bin_sizes);
                    }
                    exclusive_scan(scan_length, bin_sizes, next.bin_offsets, cu_dev);
                    if (bounded) {
                        check_cuda_errors(cudaMemcpyAsync(host_active, next.count,
                                                          sizeof(int), cudaMemcpyDeviceToHost, stream));
                    }
                    // The prefix at the padded end equals the actual bin total.
                    check_cuda_errors(cudaMemcpyAsync(host_bins, next.bin_offsets + grid_blocks_to_launch,
                                                      sizeof(int), cudaMemcpyDeviceToHost, stream));
                    cu_dev.syncStream<streamIdx::COMPUTE>();
                    if (bounded) partition_block_count[did] = *host_active;
                    bincount[did] = *host_bins;
                    if (partition_mode != 0) {
                        if (bounded) ++scratch.bounded_updates;
                        scratch.active_blocks_total += partition_block_count[did];
                        scratch.launched_blocks_total += grid_blocks_to_launch;
                    }
					timer.tock(fmt::format("GPU[{}] frame {} step {} update_partition", did, cur_frame, cur_step));

					/// neighboring blocks
					timer.tick();
					cu_dev.compute_launch({(partition_block_count[did] + 127) / 128, 128}, register_neighbor_blocks, static_cast<uint32_t>(partition_block_count[did]), partitions[rollid ^ 1][did]);
					auto prev_neighbor_block_count = nbcount[did];
					check_cuda_errors(cudaMemcpyAsync(&nbcount[did], partitions[rollid ^ 1][did].count, sizeof(int), cudaMemcpyDefault, cu_dev.stream_compute()));
					cu_dev.syncStream<streamIdx::COMPUTE>();
					timer.tock(fmt::format("GPU[{}] frame {} step {} build_partition_for_grid", did, cur_frame, cur_step));

					/// check capacity
					if(checked_counts[did][0] > 0) {
                        if(use_cuda_graphs)reset_device_graphs(did);
						grid_blocks[0][did].check_capacity(DeviceAllocator {}, cur_num_active_blocks[did]);
					}
					/// rearrange grid blocks
					timer.tick();
					grid_blocks[0][did].reset(exterior_block_count[did], cu_dev);
					cu_dev.compute_launch({prev_neighbor_block_count, config::G_BLOCKVOLUME}, copy_selected_grid_blocks, static_cast<const ivec3*>(partitions[rollid][did].active_keys), partitions[rollid ^ 1][did], static_cast<const int*>(active_block_marks), grid_blocks[1][did], grid_blocks[0][did]);
					cu_dev.syncStream<streamIdx::COMPUTE>();
					timer.tock(fmt::format("GPU[{}] frame {} step {} copy_grid_blocks", did, cur_frame, cur_step));
					/// check capacity
					if(checked_counts[did][0] > 0) {
                        if(use_cuda_graphs)reset_device_graphs(did);
						grid_blocks[1][did].check_capacity(DeviceAllocator {}, cur_num_active_blocks[did]);
						tmps[did].resize(cur_num_active_blocks[did]);
					}
				});
				sync();

				/// halo tag
				halo_tagging();

				issue([this](int did) {
					auto& cu_dev = Cuda::ref_cuda_context(did);
					CudaTimer timer {cu_dev.stream_compute()};

					timer.tick();
					/// exterior blocks
					cu_dev.compute_launch({(partition_block_count[did] + 127) / 128, 128}, register_exterior_blocks, static_cast<uint32_t>(partition_block_count[did]), partitions[rollid ^ 1][did]);
					check_cuda_errors(cudaMemcpyAsync(&exterior_block_count[did], partitions[rollid ^ 1][did].count, sizeof(int), cudaMemcpyDefault, cu_dev.stream_compute()));
					cu_dev.syncStream<streamIdx::COMPUTE>();
					fmt::print(fmt::emphasis::bold | fg(fmt::color::yellow), "block count on device {}: {}, {}, {} [{}]; {} [{}]\n", did, partition_block_count[did], nbcount[did], exterior_block_count[did], cur_num_active_blocks[did], bincount[did], cur_num_active_bins[did]);
					timer.tock(fmt::format("GPU[{}] frame {} step {} build_partition_for_particles", did, cur_frame, cur_step));
				});
				sync();
				rollid ^= 1;
				dt = next_dt;
			}
			issue([this](int did) {
				IO::flush();
				output_model(did);
			});
			sync();
			fmt::print(
				fmt::emphasis::bold | fg(fmt::color::red),
				"-----------------------------------------------------------"
				"-----\n"
			);
		}
	}
	//NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic, readability-magic-numbers)

	//FIXME: no signed integer bitwise operations! (rollid)
	//TODO: Check magic numbers and replace by constants
	//NOLINTBEGIN(readability-magic-numbers)
	void output_model(int did) {
		auto& cu_dev = Cuda::ref_cuda_context(did);
		cu_dev.set_context();
		CudaTimer timer {cu_dev.stream_compute()};
		timer.tick();
		int particle_count	  = 0;
		int* d_particle_count = static_cast<int*>(cu_dev.borrow(sizeof(int)));
		check_cuda_errors(cudaMemsetAsync(d_particle_count, 0, sizeof(int), cu_dev.stream_compute()));
		match(particle_bins[rollid][did])([this, &cu_dev, &did, &d_particle_count](const auto& particle_buffer) {
			cu_dev.compute_launch({partition_block_count[did], 128}, retrieve_particle_buffer, partitions[rollid][did], partitions[rollid ^ 1][did], particle_buffer, particles[did], d_particle_count);
		});
		check_cuda_errors(cudaMemcpyAsync(&particle_count, d_particle_count, sizeof(int), cudaMemcpyDefault, cu_dev.stream_compute()));
		cu_dev.syncStream<streamIdx::COMPUTE>();
		fmt::print(fg(fmt::color::red), "total number of particles {}\n", particle_count);
		models[did].resize(particle_count);
		check_cuda_errors(cudaMemcpyAsync(models[did].data(), (void*) &particles[did].val_1d(_0, 0), sizeof(std::array<float, 3>) * (particle_count), cudaMemcpyDefault, cu_dev.stream_compute()));
		cu_dev.syncStream<streamIdx::COMPUTE>();
        double sums[3]={0,0,0}, squares[3]={0,0,0};int finite=1;
        for(const auto& position:models[did])for(int axis=0;axis<3;++axis) {
            const double value=position[axis];if(!std::isfinite(value))finite=0;
            sums[axis]+=value;squares[axis]+=value*value;
        }
        fmt::print("MGSP_VALIDATE device={} frame={} particles={} finite={} sx={:.12g} sy={:.12g} sz={:.12g} qx={:.12g} qy={:.12g} qz={:.12g}\n",
                   did,cur_frame,particle_count,finite,sums[0],sums[1],sums[2],squares[0],squares[1],squares[2]);
        if(!finite || particle_count!=static_cast<int>(particle_counts[did])) {
            std::fprintf(stderr,"MGSP_VALIDATION_FAILURE device=%d frame=%llu\n",did,static_cast<unsigned long long>(cur_frame));std::abort();
        }
		std::string fn = std::string {"model"} + "_dev[" + std::to_string(did) + "]_frame[" + std::to_string(cur_frame) + "].bgeo";
		IO::insert_job([fn, model = models[did]]() {
			write_partio<float, config::NUM_DIMENSIONS>(fn, model);
		});
		timer.tock(fmt::format("GPU[{}] frame {} step {} retrieve_particles", did, cur_frame, cur_step));
	}
	//NOLINTEND(readability-magic-numbers)

	//FIXME: no signed integer bitwise operations! (rollid)
	//TODO: Check magic numbers and replace by constants
	//NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic, readability-magic-numbers)Current c++ version does not yet support std::span
    template<typename CudaContext>
    void audit_bucket_occupancy(int did, const char* phase, const Partition<1>& partition,
                                int candidate_blocks, CudaContext& cu_dev) {
        if (!bucket_audit_every) return;
        if (candidate_blocks < 0 || candidate_blocks > partition.capacity) {
            fmt::print(stderr, "MGSP_BUCKET_AUDIT: invalid candidate count\n");
            std::abort();
        }
        const int cells_per_block = config::G_BLOCKVOLUME;
        const int limit = config::G_MAX_PARTICLES_IN_CELL;
        std::vector<int> counts(static_cast<std::size_t>(candidate_blocks) * cells_per_block);
        if (!counts.empty()) {
            check_cuda_errors(cudaMemcpyAsync(counts.data(), partition.cell_particle_counts,
                                             counts.size() * sizeof(int), cudaMemcpyDeviceToHost,
                                             cu_dev.stream_compute()));
            cu_dev.template syncStream<streamIdx::COMPUTE>();
        }
        std::map<int, uint64_t> hist;
        uint64_t entries = 0;
        int active = 0, peak_cell = 0, peak_block = 0;
        for (int b=0; b<candidate_blocks; ++b) {
            int n = 0;
            for (int i=0; i<cells_per_block; ++i) {
                const int count = counts[static_cast<std::size_t>(b) * cells_per_block + i];
                if (count < 0 || (!pooled_indices && count > limit)) {
                    fmt::print(stderr, "MGSP_BUCKET_AUDIT: invalid cell occupancy {}\n", count);
                    std::abort();
                }
                ++hist[count];
                n += count;
                if (count > peak_cell) peak_cell = count;
            }
            entries += n;
            if (n) ++active;
            if (n > peak_block) peak_block = n;
        }
        std::string occupancy;
        for (const auto& [i, n] : hist) {
            if (!occupancy.empty()) occupancy += ';';
            occupancy += std::to_string(i) + ':' + std::to_string(n);
        }
        auto slots_per_partition = [cells_per_block, limit](auto capacity) {
            return static_cast<uint64_t>(capacity) * cells_per_block * limit;
        };
        const uint64_t slots = slots_per_partition(partitions[0][did].capacity)
                             + slots_per_partition(partitions[1][did].capacity);
        const uint64_t payload = packed_buckets
            ? (sizeof(MgspSlottedRecord) + 2 * sizeof(int)) * particle_counts[did] + sizeof(int)
              + 2 * sizeof(int) * (partitions[0][did].capacity + partitions[1][did].capacity)
            : slots * sizeof(int) * (pooled_indices ? 1 : 2)
              + (pooled_indices ? sizeof(MgspBucketRecord) * particle_counts[did] + sizeof(int) : 0);
        std::size_t free_bytes = 0, total_bytes = 0;
        check_cuda_errors(cudaMemGetInfo(&free_bytes, &total_bytes));
        fmt::print("MGSP_DEVICE_MEMORY device={} used_bytes={}\n", did, total_bytes - free_bytes);
        fmt::print("MGSP_BUCKET_AUDIT device={} phase={} step={} particles={} candidates={} active={} "
                   "cells_per_block={} cell_limit={} peak_cell={} peak_block={} entries={} "
                   "bucket_payload_bytes={} histogram={}\n",
                   did, phase, cur_step, particle_counts[did], candidate_blocks, active,
                   cells_per_block, pooled_indices ? 0 : limit, peak_cell, peak_block, entries,
                   payload, occupancy.empty() ? "-" : occupancy);
    }

	void initial_setup() {
		issue([this](int did) {
			auto& cu_dev = Cuda::ref_cuda_context(did);
			cu_dev.set_context();
			CudaTimer timer {cu_dev.stream_compute()};
			timer.tick();
			cu_dev.compute_launch({(particle_counts[did] + 255) / 256, 256}, activate_blocks, particle_counts[did], particles[did], partitions[rollid ^ 1][did]);
			check_cuda_errors(cudaMemcpyAsync(&partition_block_count[did], partitions[rollid ^ 1][did].count, sizeof(int), cudaMemcpyDefault, cu_dev.stream_compute()));
			timer.tock(fmt::format("GPU[{}] step {} init_table", did, cur_step));

			timer.tick();
			cu_dev.reset_mem();
			// particle block
            partitions[rollid ^ 1][did].reset_index_pool(cu_dev.stream_compute(),
                                                          partition_block_count[did]);
            cu_dev.compute_launch({(particle_counts[did] + 255) / 256, 256},
                                  mgsp_bucket_init, particle_counts[did], particles[did], partitions[rollid ^ 1][did]);
			// bucket, bin_offsets
			cu_dev.syncStream<streamIdx::COMPUTE>();
            build_buckets(partitions[rollid ^ 1][did], partitions[rollid ^ 1][did],
                          partition_block_count[did], cu_dev);
            audit_bucket_occupancy(did, "init", partitions[rollid ^ 1][did],
                                   partition_block_count[did], cu_dev);
			{
				int* bin_sizes = tmps[did].bin_sizes;
				cu_dev.compute_launch({(partition_block_count[did] + 1 + 127) / 128, 128}, compute_bin_capacity, partition_block_count[did] + 1, static_cast<const int*>(partitions[rollid ^ 1][did].particle_bucket_sizes), bin_sizes);
				exclusive_scan(partition_block_count[did] + 1, bin_sizes, partitions[rollid ^ 1][did].bin_offsets, cu_dev);
				check_cuda_errors(cudaMemcpyAsync(&bincount[did], partitions[rollid ^ 1][did].bin_offsets + partition_block_count[did], sizeof(int), cudaMemcpyDefault, cu_dev.stream_compute()));
				cu_dev.syncStream<streamIdx::COMPUTE>();
			}
			match(particle_bins[rollid][did])([this, &cu_dev, &did](const auto& particle_buffer) {
				cu_dev.compute_launch({partition_block_count[did], 128}, array_to_buffer, particles[did], particle_buffer, partitions[rollid ^ 1][did]);
			});
			// grid block
			cu_dev.compute_launch({(partition_block_count[did] + 127) / 128, 128}, register_neighbor_blocks, static_cast<uint32_t>(partition_block_count[did]), partitions[rollid ^ 1][did]);
			check_cuda_errors(cudaMemcpyAsync(&nbcount[did], partitions[rollid ^ 1][did].count, sizeof(int), cudaMemcpyDefault, cu_dev.stream_compute()));
			cu_dev.syncStream<streamIdx::COMPUTE>();
			cu_dev.compute_launch({(partition_block_count[did] + 127) / 128, 128}, register_exterior_blocks, static_cast<uint32_t>(partition_block_count[did]), partitions[rollid ^ 1][did]);
			check_cuda_errors(cudaMemcpyAsync(&exterior_block_count[did], partitions[rollid ^ 1][did].count, sizeof(int), cudaMemcpyDefault, cu_dev.stream_compute()));
			cu_dev.syncStream<streamIdx::COMPUTE>();
			timer.tock(fmt::format("GPU[{}] step {} init_partition", did, cur_step));

			fmt::print(fmt::emphasis::bold | fg(fmt::color::yellow), "block count on device {}: {}, {}, {} [{}]; {} [{}]\n", did, partition_block_count[did], nbcount[did], exterior_block_count[did], cur_num_active_blocks[did], bincount[did], cur_num_active_bins[did]);
		});
		sync();

		halo_tagging();

		issue([this](int did) {
			auto& cu_dev = Cuda::ref_cuda_context(did);
			CudaTimer timer {cu_dev.stream_compute()};

			/// need to copy halo tag info as well
			partitions[rollid ^ 1][did].copy_to(partitions[rollid][did], exterior_block_count[did], cu_dev.stream_compute());
            if (packed_buckets) {
                check_cuda_errors(cudaMemcpyAsync(partitions[rollid][did].bucket_offsets,
                    partitions[rollid ^ 1][did].bucket_offsets, sizeof(int) * partition_block_count[did],
                    cudaMemcpyDeviceToDevice, cu_dev.stream_compute()));
            }
			check_cuda_errors(cudaMemcpyAsync(partitions[rollid][did].active_keys, partitions[rollid ^ 1][did].active_keys, sizeof(ivec3) * exterior_block_count[did], cudaMemcpyDefault, cu_dev.stream_compute()));
			cu_dev.syncStream<streamIdx::COMPUTE>();

			timer.tick();
			grid_blocks[0][did].reset(nbcount[did], cu_dev);
			cu_dev.compute_launch({(particle_counts[did] + 255) / 256, 256}, rasterize, particle_counts[did], particles[did], grid_blocks[0][did], partitions[rollid][did], dt, get_mass(did));
			cu_dev.compute_launch({partition_block_count[did], 128}, init_adv_bucket, static_cast<const int*>(partitions[rollid][did].particle_bucket_sizes), partitions[rollid][did].blockbuckets, static_cast<const int*>(partitions[rollid][did].bucket_offsets));
			cu_dev.syncStream<streamIdx::COMPUTE>();
			timer.tock(fmt::format("GPU[{}] step {} init_grid", did, cur_step));
		});
		sync();

		collect_halo_grid_blocks(0);
		reduce_halo_grid_blocks(0);
	}
	//NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic, readability-magic-numbers)

	//FIXME: no signed integer bitwise operations! (rollid)
	//TODO: Check magic numbers and replace by constants
	//NOLINTBEGIN(cppcoreguidelines-pro-bounds-pointer-arithmetic, readability-magic-numbers)Current c++ version does not yet support std::span
	void halo_tagging() {
		issue([this](int did) {
			auto& cu_dev = Cuda::ref_cuda_context(did);
			cu_dev.reset_mem();
			for(int otherdid = 0; otherdid < config::G_DEVICE_COUNT; otherdid++) {
				if(otherdid != did) {
					halo_block_ids[did][otherdid] = static_cast<ivec3*>(cu_dev.borrow(sizeof(ivec3) * nbcount[otherdid]));
				}
			}
			/// init halo blockids
			output_halo_grid_blocks[did].init_blocks(TempAllocator {did}, nbcount[did]);
			input_halo_grid_blocks[did].init_blocks(TempAllocator {did}, nbcount[did]);
		});
		sync();
		issue([this](int did) {
			auto& cu_dev = Cuda::ref_cuda_context(did);
			/// prepare counts
			output_halo_grid_blocks[did].reset_counts(cu_dev.stream_compute());
			cu_dev.syncStream<streamIdx::COMPUTE>();
			/// sharing local active blocks
			for(int otherdid = 0; otherdid < config::G_DEVICE_COUNT; otherdid++) {
				if(otherdid != did) {
					check_cuda_errors(cudaMemcpyAsync(halo_block_ids[otherdid][did], partitions[rollid ^ 1][did].active_keys, sizeof(ivec3) * nbcount[did], cudaMemcpyDefault, cu_dev.stream_spare(otherdid)));
					cu_dev.spare_event_record(otherdid);
				}
			}
		});
		sync();
		issue([this](int did) {
			auto& cu_dev = Cuda::ref_cuda_context(did);
			CudaTimer timer {cu_dev.stream_compute()};
			timer.tick();
			/// init overlap marks
			partitions[rollid ^ 1][did].reset_overlap_marks(nbcount[did], cu_dev.stream_compute());
			cu_dev.syncStream<streamIdx::COMPUTE>();
			/// receiving active blocks from other devices
			for(int otherdid = 0; otherdid < config::G_DEVICE_COUNT; otherdid++) {
				if(otherdid != did) {
					cu_dev.spareStreamWaitForEvent(otherdid, Cuda::ref_cuda_context(otherdid).event_spare(did));
					cu_dev.spare_launch(otherdid, {(nbcount[otherdid] + 127) / 128, 128}, mark_overlapping_blocks, static_cast<uint32_t>(nbcount[otherdid]), otherdid, static_cast<const ivec3*>(halo_block_ids[did][otherdid]), partitions[rollid ^ 1][did], output_halo_grid_blocks[did].counts + otherdid, output_halo_grid_blocks[did].buffers[otherdid]);
					cu_dev.spare_event_record(otherdid);
					cu_dev.computeStreamWaitForEvent(cu_dev.event_spare(otherdid));
				}
			}
			// self halo particle block
			partitions[rollid ^ 1][did].reset_halo_count(cu_dev.stream_compute());
			cu_dev.compute_launch({(partition_block_count[did] + 127) / 128, 128}, collect_blockids_for_halo_reduction, static_cast<uint32_t>(partition_block_count[did]), did, partitions[rollid ^ 1][did]);
			/// retrieve counts
			partitions[rollid ^ 1][did].retrieve_halo_count(cu_dev.stream_compute());
			output_halo_grid_blocks[did].retrieve_counts(cu_dev.stream_compute());
			cu_dev.syncStream<streamIdx::COMPUTE>();
			timer.tock(fmt::format("GPU[{}] step {} halo_tagging", did, cur_step));

			fmt::print(fg(fmt::color::green), "halo particle blocks[{}]: {}\n", did, partitions[rollid ^ 1][did].h_count);
			for(int otherdid = 0; otherdid < config::G_DEVICE_COUNT; otherdid++) {
				fmt::print(fg(fmt::color::green), "halo grid blocks[{}][{}]: {}\n", did, otherdid, output_halo_grid_blocks[did].h_counts[otherdid]);
			}
		});
		sync();
	}
	//NOLINTEND(cppcoreguidelines-pro-bounds-pointer-arithmetic, readability-magic-numbers)

	void collect_halo_grid_blocks(int gid = 1) {
		/// init halo grid blocks
		issue([this](int did) {
			std::vector<uint32_t> counts(config::G_DEVICE_COUNT);
			output_halo_grid_blocks[did].init_buffer(TempAllocator {did}, output_halo_grid_blocks[did].h_counts);
			for(int otherdid = 0; otherdid < config::G_DEVICE_COUNT; otherdid++) {
				counts[otherdid] = (otherdid != did) ? output_halo_grid_blocks[otherdid].h_counts[did] : 0;
			}
			input_halo_grid_blocks[did].init_buffer(TempAllocator {did}, counts);
		});
		sync();
		issue([this, gid](int did) {
			auto& cu_dev = Cuda::ref_cuda_context(did);
			CppTimer timer {};
			timer.tick();
			/// sharing local active blocks
			for(int otherdid = 0; otherdid < config::G_DEVICE_COUNT; otherdid++) {
				if(otherdid != did) {
					if(output_halo_grid_blocks[did].h_counts[otherdid] > 0) {
						auto& count = output_halo_grid_blocks[did].h_counts[otherdid];
						cu_dev.spare_launch(otherdid, {count, config::G_BLOCKVOLUME}, collect_grid_blocks, grid_blocks[gid][did], partitions[rollid][did], output_halo_grid_blocks[did].buffers[otherdid]);
						output_halo_grid_blocks[did].send(input_halo_grid_blocks[otherdid], did, otherdid, cu_dev.stream_spare(otherdid));
						cu_dev.spare_event_record(otherdid);
					} else {
						input_halo_grid_blocks[otherdid].h_counts[did] = 0;
					}
				}
			}
			timer.tock(fmt::format("GPU[{}] step {} collect_send_halo_grid", did, cur_step));
		});
		sync();
	}

	void reduce_halo_grid_blocks(int gid = 1) {
		issue([this, gid](int did) {
			auto& cu_dev = Cuda::ref_cuda_context(did);
			CppTimer timer {};
			timer.tick();
			/// receiving active blocks from other devices
			for(int otherdid = 0; otherdid < config::G_DEVICE_COUNT; otherdid++) {
				if(otherdid != did) {
					if(input_halo_grid_blocks[did].h_counts[otherdid] > 0) {
						cu_dev.spareStreamWaitForEvent(otherdid, Cuda::ref_cuda_context(otherdid).event_spare(did));
						cu_dev.spare_launch(otherdid, {input_halo_grid_blocks[did].h_counts[otherdid], config::G_BLOCKVOLUME}, reduce_grid_blocks, grid_blocks[gid][did], partitions[rollid][did], input_halo_grid_blocks[did].buffers[otherdid]);
						cu_dev.spare_event_record(otherdid);
						cu_dev.computeStreamWaitForEvent(cu_dev.event_spare(otherdid));
					}
				}
			}
			cu_dev.syncStream<streamIdx::COMPUTE>();
			timer.tock(fmt::format("GPU[{}] step {} receive_reduce_halo_grid", did, cur_step));
		});
		sync();
	}
};

}// namespace mn

#endif