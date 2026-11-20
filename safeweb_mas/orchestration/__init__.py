"""Orchestration of the five-agent pipeline (issue #5).

Kept import-light on purpose: agents import ``orchestration.blackboard`` and the pipeline imports
the agents, so this module must not import ``pipeline`` at package level.
"""
