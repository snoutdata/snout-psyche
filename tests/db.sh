#!/usr/bin/env bash
# The request log against a real Postgres: a throwaway Postgres 19 on its own network, and the stack's
# dev container joined to it with PSYCHE_TEST_DATABASE_URL set, running the crate's whole suite,
# database tests included (they skip without it).
#
#   bash tests/db.sh
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
engine="${STACK_ENGINE:-docker}"
net="psyche-db-$$"
pg="psyche-pg-$$"

"$engine" network create "$net" >/dev/null
cleanup() {
	"$engine" rm -f "$pg" >/dev/null 2>&1 || true
	"$engine" network rm "$net" >/dev/null 2>&1 || true
}
trap cleanup EXIT
# pgvector's image is Postgres 19 with the extension, which the automatic embedding test needs.
"$engine" run -d --rm --name "$pg" --network "$net" -e POSTGRES_PASSWORD=test "${PSYCHE_TEST_PG_IMAGE:-pgvector/pgvector:pg19}" >/dev/null
# Over TCP: while it initialises, the image runs a temporary server on its socket alone.
until "$engine" exec "$pg" psql -h 127.0.0.1 -U postgres -tAc 'select 1' >/dev/null 2>&1; do sleep 0.5; done

# The stack's dev container: two levels up in the monorepo, one in the published repository.
dev="$here/../../scripts/dev.sh"
[ -f "$dev" ] || dev="$here/../scripts/dev.sh"

STACK_DEV_ARGS="--network $net -e PSYCHE_TEST_DATABASE_URL=postgres://postgres:test@$pg:5432/postgres" \
	bash "$dev" cargo test -p snout-psyche -- --nocapture
