import threading
import uuid
from typing import Dict, Optional


STEP_SECONDS = 1
SCRIPT = [
    ('agent', 'Hello, this is Junaya AI. How can I help you today?'),
    ('callee', 'I am interested in your AI services.'),
]


class DialerManager:
    """Simulated dialer manager for backend testing.

    start_call(phone_number) -> call_id
    stop_call(call_id) -> bool
    get_status(call_id) -> dict | None
    """

    def __init__(self):
        self.calls: Dict[str, Dict] = {}
        self._stop_events: Dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def start_call(self, phone_number: str) -> str:
        call_id = str(uuid.uuid4())
        call = {
            'phone_number': phone_number,
            'status': 'ringing',
            'transcript': [],
        }
        stopped = threading.Event()
        self.calls[call_id] = call
        self._stop_events[call_id] = stopped

        # Start a thread to simulate call progression
        def _simulate():
            for speaker, text in SCRIPT:
                # wait() returns True as soon as the call is stopped
                if stopped.wait(STEP_SECONDS):
                    return
                call['transcript'].append({'from': speaker, 'text': text})
            if not stopped.wait(STEP_SECONDS):
                with self._lock:
                    if call['status'] == 'in-progress':
                        call['status'] = 'completed'

        call['status'] = 'in-progress'
        threading.Thread(target=_simulate, daemon=True).start()
        return call_id

    def stop_call(self, call_id: str) -> bool:
        with self._lock:
            call = self.calls.get(call_id)
            if call is None or call['status'] in ('completed', 'stopped'):
                return False
            call['status'] = 'stopped'
            self._stop_events[call_id].set()
            return True

    def get_status(self, call_id: str) -> Optional[Dict]:
        return self.calls.get(call_id)
