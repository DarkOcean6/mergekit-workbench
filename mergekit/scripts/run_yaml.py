# Copyright (C) 2026 Arcee AI
# SPDX-License-Identifier: LGPL-3.0-only


import os
import re
import sys
from pathlib import Path

import click
import yaml

from mergekit.config import MergeConfiguration
from mergekit.merge import run_merge
from mergekit.options import MergeOptions, PrettyPrintHelp, add_merge_options


@click.command("mergekit-yaml", cls=PrettyPrintHelp)
@click.argument("config_file")
@click.argument("out_path")
@click.option("--analysis",type=click.Choice(["basic","detailed","exhaustive"]), default="basic")
@click.option("--no-report",is_flag=True)
@click.option("--report-dir",type=click.Path())
@click.option("--dry-run",is_flag=True)
@click.option("--host",is_flag=True)
@click.option("--method-dir",multiple=True,type=click.Path(exists=True))
@add_merge_options
def main(
    merge_options: MergeOptions,
    config_file: str,
    out_path: str, analysis, no_report, report_dir, dry_run, host, method_dir,
):
    merge_options.apply_global_options()

    with open(config_file, "r", encoding="utf-8") as file:
        config_source = file.read()

    from mergekit.workbench import audit, plugins
    from mergekit.workbench.checkpoint import Checkpoint
    from mergekit.workbench.state import remember
    from mergekit.workbench.inspect_model import inspect

    if re.search(r"(?<![a-zA-Z0-9])hf_[A-Za-z0-9]{20,}|https?://[^/\s]+:[^/\s]+@", config_source):
        raise click.ClickException("Remove embedded credentials. Use hf auth login.")
    plugins.discover(method_dir)
    output = Path(out_path).resolve()
    root = Path(report_dir or (str(output)+".merge-report")).resolve()
    if not dry_run and output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise click.ClickException("Choose a new or empty output directory")
    if not no_report and root.is_relative_to(output):
        raise click.ClickException("Report directory must be outside the model")
    if host and not merge_options.safe_serialization:
        raise click.ClickException("Hosting requires safetensors")
    report = None
    status = "FAILED"
    try:
        raw = yaml.safe_load(config_source)
        cfg = MergeConfiguration.model_validate(raw)
        for ref in cfg.referenced_models():
            source = Path(ref.model.path).resolve()
            if source.exists() and (output.is_relative_to(source) or (not no_report and root.is_relative_to(source))):
                raise click.ClickException("Output and report must be outside input directories")
        if dry_run:
            return inspect(cfg, merge_options, output)
        if merge_options.language_only_merge and not str(cfg.referenced_models()[0].config().model_type).startswith("gemma4"):
            raise click.ClickException("Language-only policy currently supports Gemma 4")
        if not no_report:
            if analysis == "exhaustive":
                click.echo("Warning: exhaustive analysis scans every comparable element per input.")
            report = audit.active = audit.Audit(root, config_source, analysis)
            (report.path/"resolved-config.yml").write_text(cfg.to_yaml())
            report.event("configuration", method=cfg.merge_method, language_only=merge_options.language_only_merge,
                         metadata=plugins.metadata.get(cfg.merge_method, {}))
        expected = None
        if str(cfg.referenced_models()[0].config(trust_remote_code=merge_options.trust_remote_code).model_type).startswith("gemma4"):
            reference = cfg.base_model or cfg.referenced_models()[0]
            expected = Checkpoint(reference.local_path(merge_options.transformers_cache))
        run_merge(cfg, out_path, options=merge_options, config_source=config_source)
        if merge_options.safe_serialization:
            result = Checkpoint(output)
            if expected:
                expected.compatible(result, align=True)
            if report:
                report.event("verified", bytes=result.size, tensors=len(result.tensors))
        status = "SUCCESS"
    except BaseException as exc:
        status = "FAILED " + type(exc).__name__
        raise
    finally:
        audit.active = None
        if report:
            report.finish(status)
    if merge_options.safe_serialization:
        remember(output)
    if host:
        os.execv(sys.executable, [sys.executable, "-m", "mergekit.workbench.serve", str(output)])


if __name__ == "__main__":
    main()
