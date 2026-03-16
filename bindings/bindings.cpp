/**
 * pybind11 gram_core
 */

#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/stl.h>

#ifdef GRAM_WITH_TORCH
#include <torch/extension.h>   // torch::Tensor <-> Python auto conversion
#endif

#include "gram/types.hpp"
#include "gram/spatial_compat.hpp"
#include "gram/svd_solver.hpp"
#include "gram/clique.hpp"
#include "gram/refinement.hpp"
#include "gram/registration.hpp"
#include "gram/eval.hpp"
#include "gram/gpu_backend.hpp"

namespace py = pybind11;
using namespace gram;

PYBIND11_MODULE(pygram, m) {
    m.doc() = "GRAM-Sim3 point cloud registration library";

    // enums
    py::enum_<Metric>(m, "Metric")
        .value("IN",  Metric::IN)
        .value("MAE", Metric::MAE)
        .value("MSE", Metric::MSE);

    py::enum_<RefineMode>(m, "RefineMode")
        .value("Classic",     RefineMode::Classic)
        .value("Progressive", RefineMode::Progressive)
        .value("GNC",         RefineMode::GNC);

    py::enum_<FusionMode>(m, "FusionMode")
        .value("Sum",      FusionMode::Sum)
        .value("Max",      FusionMode::Max)
        .value("Adaptive", FusionMode::Adaptive);

    // Stats
    py::class_<Stats>(m, "Stats")
        .def(py::init<>())
        .def("getf", &Stats::getf, py::arg("key"), py::arg("default_val") = 0.0)
        .def("geti", &Stats::geti, py::arg("key"), py::arg("default_val") = 0)
        .def("gets", &Stats::gets, py::arg("key"), py::arg("default_val") = "");

    // TransformResult
    py::class_<TransformResult>(m, "TransformResult")
        .def(py::init<>())
        .def_readwrite("T", &TransformResult::T)
        .def_readwrite("R", &TransformResult::R)
        .def_readwrite("t", &TransformResult::t)
        .def_readwrite("s", &TransformResult::s)
        .def_readwrite("stats", &TransformResult::stats);

    // RegistrationConfig
    py::class_<RegistrationConfig>(m, "RegistrationConfig")
        .def(py::init<>())
        .def_readwrite("with_scaling",        &RegistrationConfig::with_scaling)
        .def_readwrite("tau_compat",          &RegistrationConfig::tau_compat)
        .def_readwrite("tau_inlier",          &RegistrationConfig::tau_inlier)
        .def_readwrite("use_gpu",             &RegistrationConfig::use_gpu)
        .def_readwrite("gpu_device",          &RegistrationConfig::gpu_device)
        .def_readwrite("use_sc2",             &RegistrationConfig::use_sc2)
        .def_readwrite("use_clique",          &RegistrationConfig::use_clique)
        .def_readwrite("num_pivot",           &RegistrationConfig::num_pivot)
        .def_readwrite("refine_iter",         &RegistrationConfig::refine_iter)
        .def_readwrite("use_lgr",             &RegistrationConfig::use_lgr)
        .def_readwrite("use_multi_hypo",      &RegistrationConfig::use_multi_hypo)
        .def_readwrite("metric",              &RegistrationConfig::metric)
        .def_readwrite("hard",                &RegistrationConfig::hard)
        .def_readwrite("radiu_nms",           &RegistrationConfig::radiu_nms)
        .def_readwrite("num_hypo",            &RegistrationConfig::num_hypo)
        .def_readwrite("lgr_keep_ratio",      &RegistrationConfig::lgr_keep_ratio)
        .def_readwrite("classic_mode",        &RegistrationConfig::classic_mode)
        .def_readwrite("use_advanced",        &RegistrationConfig::use_advanced)
        .def_readwrite("use_multiscale",      &RegistrationConfig::use_multiscale)
        .def_readwrite("use_4clique",         &RegistrationConfig::use_4clique)
        .def_readwrite("use_confidence_scoring", &RegistrationConfig::use_confidence_scoring)
        .def_readwrite("refine_mode",         &RegistrationConfig::refine_mode)
        .def_readwrite("confidence_alpha",    &RegistrationConfig::confidence_alpha)
        .def_readwrite("use_hybrid",          &RegistrationConfig::use_hybrid)
        .def_readwrite("auto_scale_mode",     &RegistrationConfig::auto_scale_mode);

    // registration
    m.def("enhanced_registration", &enhanced_registration,
          py::arg("src"), py::arg("dst"),
          py::arg("cfg") = RegistrationConfig(),
          "Enhanced point cloud registration");

    m.def("robust_registration", &robust_registration,
          py::arg("src"), py::arg("dst"),
          py::arg("with_scaling") = false,
          py::arg("tau_compat") = 0.1f,
          py::arg("tau_inlier") = 0.1f,
          py::arg("use_sc2_prefilter") = true,
          py::arg("filter_ratio") = 0.2f,
          py::arg("max_iter") = 30);

    m.def("ransac_registration", &ransac_registration,
          py::arg("src"), py::arg("dst"),
          py::arg("with_scaling") = false,
          py::arg("tau_inlier") = 0.1f,
          py::arg("n_iter") = 1000,
          py::arg("sample_size") = 3,
          py::arg("refine_iter") = 20,
          py::arg("seed") = 42u);

    // eval
    m.def("rotation_error_deg", &rotation_error_deg);
    m.def("translation_error",  &translation_error);
    m.def("scale_error",        &scale_error);
    m.def("gpu_backend_available", &gpu_backend_available);

    // low-level
    m.def("compute_spatial_compatibility", &compute_spatial_compatibility,
          py::arg("src"), py::arg("dst"),
          py::arg("tau") = 0.1f,
          py::arg("use_sc2") = true,
          py::arg("hard") = true,
          py::arg("radiu_nms") = -1.0f);

    m.def("power_iteration_weights", &power_iteration_weights,
          py::arg("M"), py::arg("num_iter") = 10, py::arg("eps") = 1e-6f);

#ifdef GRAM_WITH_TORCH
    m.def("enhanced_registration_tensor", &enhanced_registration_tensor,
          py::arg("src"), py::arg("dst"),
          py::arg("cfg") = RegistrationConfig(),
          "Zero-copy tensor-based registration (GPU tensors in, no extra copies)");
#endif
}

