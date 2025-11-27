import threading
import time
import uuid
from typing import Dict, Optional


class DialerManager:
    """Simulated dialer manager for backend testing.

    start_call(phone_number) -> call_id
    stop_call(call_id) -> bool
    get_status(call_id) -> dict | None
    """

    def __init__(self):
        self.calls: Dict[str, Dict] = {}

    def start_call(self, phone_number: str) -> str:
        call_id = str(uuid.uuid4())
        call = {
            'phone_number': phone_number,
            'status': 'ringing',
            'transcript': [],
        }
        self.calls[call_id] = call

        # Start a thread to simulate call progression
        def _simulate():
            try:
                call['status'] = 'in-progress'
                # Simulate short conversation
                time.sleep(1)
                call['transcript'].append({'from': 'agent', 'text': 'Hello, this is Junaya AI. How can I help you today?'})
                time.sleep(1)
                call['transcript'].append({'from': 'callee', 'text': 'I am interested in your AI services.'})
                time.sleep(1)
                call['status'] = 'completed'
            except Exception:
                call['status'] = 'error'

        t = threading.Thread(target=_simulate, daemon=True)
        t.start()
        return call_id

    def stop_call(self, call_id: str) -> bool:
        if call_id not in self.calls:
            return False
        if self.calls[call_id]['status'] in ('completed', 'stopped'):
            return False
        self.calls[call_id]['status'] = 'stopped'
        return True

    def get_status(self, call_id: str) -> Optional[Dict]:
        return self.calls.get(call_id)
