"""E1: priority queue for waiting jobs. Highest priority first (SP1), earlier submission wins ties (FR4)."""
import heapq


class JobQueue:
    """Binary min-heap keyed on (-priority, submitted_at, job_id).

    Building it is O(n) (heapify) and push/pop are O(log n), so we never re-sort the whole list.
    """

    def __init__(self, jobs=()):
        jobs = list(jobs)
        self._heap = [self._key(job) for job in jobs]
        heapq.heapify(self._heap)
        self._jobs = {job["job_id"]: job for job in jobs}

    @staticmethod
    def _key(job):
        # heapq is a min-heap, so negate the priority to get the highest one out first.
        # job_id is last so two keys are never equal and Python never has to compare dicts.
        return (-job["priority"], job["submitted_at"], job["job_id"])

    def push(self, job):
        self._jobs[job["job_id"]] = job
        heapq.heappush(self._heap, self._key(job))

    def pop(self):
        """Remove and return the best job (smallest key)."""
        _, _, job_id = heapq.heappop(self._heap)
        return self._jobs.pop(job_id)

    def __len__(self):
        return len(self._heap)
