#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CI tests for clustering / compositional analysis on the K-412 mini ledger."""

from pathlib import Path

import autoemx
from autoemx._version import CLUSTERING_LEGACY_VERSION, LEGACY_VERSION
from autoemx.runners.analyze_sample import analyze_sample

from ci_paths import K412_CLUSTER_MINI_ID


def test_compositional_analysis_clustering(results_path):
    analyzer = analyze_sample(
        sample_ID=K412_CLUSTER_MINI_ID,
        results_path=results_path,
        k_forced=2,
        clustering_method="kmeans",
        max_analytical_error_percent=5,
        quant_flags_accepted=[0, -1],
        show_plots=False,
        plot_custom_plots=False,
        show_unused_compositions_cluster_plot=False,
        output_filename_suffix="_ci",
    )

    assert analyzer is not None
    clustering_cfg = getattr(analyzer, "clustering_cfg", None)
    assert clustering_cfg is not None
    resolved_k = getattr(clustering_cfg, "k_resolved", None) or getattr(
        clustering_cfg, "k_forced", None
    )
    assert resolved_k == 2


def _summary_sections(analyzer):
    summary = (Path(analyzer.analysis_dir) / "Analysis_config_summary.txt").read_text()
    return summary.split("CLUSTERING CONFIGURATIONS")


def test_config_summary_reports_version_and_creation_time(results_path):
    # The summary reports the AutoEMX version and creation time of the quantification run and of the clustering
    # config. This K-412 ledger predates both fields, and k_forced=2 reuses its stored clustering config.
    kwargs = dict(sample_ID=K412_CLUSTER_MINI_ID, results_path=results_path, clustering_method="kmeans",
                  max_analytical_error_percent=5, quant_flags_accepted=[0, -1], show_plots=False,
                  plot_custom_plots=False, show_unused_compositions_cluster_plot=False)
    quant_section, clustering_section = _summary_sections(analyze_sample(k_forced=2, **kwargs))
    assert f"AutoEMX version      : {LEGACY_VERSION}" in quant_section
    assert "Created              : unknown" in quant_section
    assert f"AutoEMX version      : {CLUSTERING_LEGACY_VERSION}" in clustering_section
    assert "Created              : unknown" in clustering_section

    # A new k creates a new clustering config, which records the installed version and its creation time
    _, clustering_section = _summary_sections(analyze_sample(k_forced=3, **kwargs))
    assert f"AutoEMX version      : {autoemx.__version__}" in clustering_section
    assert "Created              : unknown" not in clustering_section
