"""Count candidates against the known 6,000 historical questions without locking a sample."""
import sys
from pathlib import Path
from manifest import HISTORY, construct, digest, read, write

pool, out = map(Path, sys.argv[1:])
_, audit = construct(read(pool), {"rows":[]}, audit_only=True)
write(out, dict(scope="Archived 6000 only. Eligibility is an upper bound pending complete prior inventory.",
                pool_sha256=digest(pool), historical_sha256=digest(HISTORY), counts=audit))
