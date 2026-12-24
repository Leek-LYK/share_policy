"""Rebuild TensorBoard in a fresh local directory and tail the last metrics file."""
import argparse
import json
from pathlib import Path
import statistics
import struct
import time

from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.record_writer import RecordWriter
from multi_robot_mimic.tensorboard_log import log_scalars


def first_time(run):
    # The original stream may be damaged later. Read only its first scalar.
    with next((run / 'tensorboard').glob('events.out.*')).open('rb') as src:
        for _ in range(5):
            size, = struct.unpack('<Q', src.read(8))
            src.read(4)
            event = Event.FromString(src.read(size))
            src.read(4)
            if event.step:
                return event.wall_time
    raise ValueError(f'No initial scalar in {run}')


class Scalars:
    def __init__(self, output):
        self.out = RecordWriter(output)
        self.out.write(Event(wall_time=time.time(), file_version='brain.Event:2').SerializeToString())

    def add_scalar(self, tag, value, step):
        self.event.summary.value.add(tag=tag, simple_value=float(value))

    def flush(self):
        self.out.write(self.event.SerializeToString())
        self.out.flush()

    def emit(self, row, origin):
        step = row['iteration']
        self.event = Event(step=step, wall_time=origin + row['elapsed_seconds'])
        scores = [r['rollout']['normalized_episode_return'] for r in row['robots'].values()]
        if scores and None not in scores:
            self.add_scalar('train/mean_normalized_episode_return', statistics.mean(scores), step)
        log_scalars(self, row)


def mirror(run, dest, follow):
    dest.mkdir()
    start = first_time(run)
    last = 0
    with (run / 'metrics.jsonl').open('rb') as src, (dest / f'events.out.tfevents.{int(start)}.metrics').open('xb') as out:
        writer = Scalars(out)
        while True:
            offset = src.tell()
            line = src.readline()
            if not line.endswith(b'\n'):
                if not follow:
                    if line:
                        raise ValueError('Incomplete final report')
                    return
                src.seek(offset)
                time.sleep(2)
                continue
            row = json.loads(line)
            if not last:
                origin = start - row['elapsed_seconds']
            if row['iteration'] <= last:
                raise ValueError('Expected increasing training iterations')
            writer.emit(row, origin)
            last = row['iteration']
            if last % 1000 == 0 or src.tell() == (run / 'metrics.jsonl').stat().st_size:
                print(dest.name, last, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('runs', nargs='+', type=Path)
    args = parser.parse_args()
    for i, run in enumerate(args.runs):
        mirror(run, args.output / run.name.split('_')[-1], i == len(args.runs)-1)
