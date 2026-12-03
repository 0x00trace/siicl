# Boost's headers alone, for a build that cross-compiles for Windows on Linux (see
# native/CMakeLists.txt). dynarmic needs only header-only parts of Boost (icl and variant), so the
# build host's headers serve. SIICL_BOOST_INCLUDE is a folder that holds only a link to them, so
# that the host's other system headers stay out of a build for Windows.

foreach(target Boost::boost Boost::headers)
    if (NOT TARGET ${target})
        add_library(${target} INTERFACE IMPORTED)
        set_target_properties(${target} PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${SIICL_BOOST_INCLUDE}")
    endif()
endforeach()
set(Boost_INCLUDE_DIRS "${SIICL_BOOST_INCLUDE}")
