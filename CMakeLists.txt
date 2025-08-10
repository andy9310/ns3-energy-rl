# scratch/backbone/CMakeLists.txt
cmake_minimum_required(VERSION 3.16)

# We’re already inside the main ns-3 build → imported targets exist
find_package(Python3 REQUIRED COMPONENTS Development)

add_library(ns3_backbone_ctrl MODULE backbone.cc)
set_target_properties(ns3_backbone_ctrl PROPERTIES
    PREFIX ""                               # build a .so that Python can import
)

# Link with the ns-3 module targets that the top-level build exports
target_link_libraries(ns3_backbone_ctrl
    PRIVATE
        ns3::core
        ns3::network
        ns3::internet
        ns3::point-to-point
        ns3::applications
        ns3::flow-monitor
        Python3::Python          # libpython
)

target_include_directories(ns3_backbone_ctrl PRIVATE ${Python3_INCLUDE_DIRS})
target_compile_features(ns3_backbone_ctrl PRIVATE cxx_std_23)
