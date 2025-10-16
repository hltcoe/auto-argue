import logging
import pickle

from typing import Callable, Dict, Union
from pathlib import Path
from tqdm import tqdm


logger = logging.getLogger("OffsetFile")


class OffsetFile:
    def __init__(self, fn: Path, key: Callable, offset_fn: Path = None):
        self.fn = Path(fn)
        if offset_fn is None:
            offset_fn = self.fn.parent / (self.fn.name + ".offsetmap")
        else:
            offset_fn = Path(offset_fn)

        if not offset_fn.exists():
            self.create_offsetmap(self.fn, offset_fn, key)
        loaded_fn, self.pointer_dict = pickle.load(offset_fn.open("rb"))
        self.fread = self.fn.open("rt")

    def create_offsetmap(self, fn: Path, offset_fn: Path, key: Callable[[str], str]):
        mapping = {}
        with (
            fn.open("rt") as fr,
            tqdm(desc=f"building offset map for {fn}") as progress,
        ):
            count_err = 0
            while True:
                loc = fr.tell()
                line = fr.readline()
                if line == "":
                    break

                try:
                    mapping[key(line).strip()] = loc
                    count_err = 0
                except:
                    logger.warning(f"Offset #{loc} decode error: `{line}`")
                    count_err += 1

                if count_err > 10:
                    raise Exception("Too many errors")

                progress.update()

        print(f"> Writing offset map to {offset_fn}")
        with open(offset_fn, "wb") as fw:
            pickle.dump((str(offset_fn), mapping), fw)
            fw.flush()

    def __getitem__(self, idx: str):
        if idx not in self.pointer_dict:
            return {}
        self.fread.seek(self.pointer_dict[idx])
        return self.fread.readline()

    def __contains__(self, idx: str):
        return idx in self.pointer_dict


_singletons: Dict[str, OffsetFile] = {}


def get_file_reader(fn: Union[str, Path]):
    if fn not in _singletons:
        _singletons[fn] = OffsetFile(fn, lambda x: x["id"])

    return _singletons[fn]
