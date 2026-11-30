if (CUDA_FOUND)
	add_cuda_executable(gmpm)
	option(GMPM_ENABLE_CUDA_GRAPHS "Build optional G2P2G CUDA Graph path" OFF)
	target_compile_definitions(gmpm PRIVATE
		GMPM_ENABLE_CUDA_GRAPHS=$<BOOL:${GMPM_ENABLE_CUDA_GRAPHS}>
	)
	
	set(GMPM_G2P2G_THREADS "128" CACHE STRING
	"CUDA threads per block for the G2P2G kernel")

	if(NOT GMPM_G2P2G_THREADS MATCHES "^(64|128|256)$")
		message(FATAL_ERROR
			"GMPM_G2P2G_THREADS must be 64, 128, or 256")
	endif()

	target_compile_definitions(gmpm PRIVATE
		GMPM_G2P2G_THREADS=${GMPM_G2P2G_THREADS}
	)
	target_sources(gmpm
		PRIVATE     gmpm.cu
	)
	
	target_link_libraries(gmpm PRIVATE
		mncuda
		mnio
		cxxopts
		spdlog
		fmt
		rapidjson
		range-v3
	)
	target_compile_options(gmpm PRIVATE
    		$<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
	)
	#Add headers as system headers
	get_target_property(HEADERS_CXXOPTS cxxopts INTERFACE_INCLUDE_DIRECTORIES)
	get_target_property(HEADERS_SPDLOGS spdlog INTERFACE_INCLUDE_DIRECTORIES)
	get_target_property(HEADERS_FMT fmt INTERFACE_SYSTEM_INCLUDE_DIRECTORIES)
	get_target_property(HEADERS_RAPIDJSON rapidjson INTERFACE_SYSTEM_INCLUDE_DIRECTORIES)
	get_target_property(HEADERS_RANGE_V3 range-v3 INTERFACE_SYSTEM_INCLUDE_DIRECTORIES)

	target_include_directories(gmpm
		SYSTEM
		PRIVATE ${CMAKE_SOURCE_DIR}/Library
		PRIVATE ${HEADERS_CXXOPTS}
		PRIVATE ${HEADERS_SPDLOGS}
		PRIVATE ${HEADERS_FMT}
		PRIVATE ${HEADERS_RAPIDJSON}
		PRIVATE ${HEADERS_RANGE_V3}
	)


	#Copy scene files

	install(DIRECTORY
		${CMAKE_CURRENT_LIST_DIR}/scenes DESTINATION ${CMAKE_INSTALL_BINDIR}
		#FILES_MATCHING PATTERN "*.json"
	)

endif()
