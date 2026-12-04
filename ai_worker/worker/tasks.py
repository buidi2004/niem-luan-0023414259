from worker.celery_app import celery_app


@celery_app.task(name="worker.tasks.analyze_aoi_task", bind=True)
def analyze_aoi_task(self, task_id: str, aoi_geojson: str, start_date: str, end_date: str):
    """Background Celery task for GEE fetch, sliding-window inference, and grid density."""
    self.update_state(state="STARTED", meta={"task_id": task_id, "step": "initializing"})
    # TODO(Phase 2-4): Wire init_gee(), build_s2_composite(), sliding_window_inference(),
    # apply_majority_filter(), compute_grid_density(), and persist result URLs to DB.
    return {
        "task_id": task_id,
        "status": "COMPLETED_STUB",
        "start_date": start_date,
        "end_date": end_date,
    }
