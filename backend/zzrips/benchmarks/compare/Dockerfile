# Benchmark image: the backend dev image (zzrips, Dionysus) plus GUDHI's and FastZigzag's zigzag
# engines, built from pinned upstream sources with the flags zzrips is built with (-O3 -DNDEBUG,
# no -march). FastZigzag may not be redistributed, so it is fetched here and never copied into
# the repository.
#
#   docker build -t zzrips-compare -f benchmarks/compare/Dockerfile benchmarks/compare
#   (from backend/zzrips, after `make` has built the esphea-backend-dev image)
FROM esphea-backend-dev

RUN apt-get update && apt-get install -y --no-install-recommends git libboost-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ARG GUDHI_COMMIT=5dbe510bed5d8d700ec7243fd915769fb67964a2
ARG FZZ_COMMIT=b4a076c33d4bfd8a2af06f1389429ad538c225e2
ARG PHAT_COMMIT=ca9dc645221dcdf42ecf7bb171983b6a819a468d
WORKDIR /opt/third_party
RUN for spec in "gudhi https://github.com/GUDHI/gudhi-devel $GUDHI_COMMIT" \
                "fzz https://github.com/taohou01/fzz $FZZ_COMMIT" \
                "phat https://github.com/blazs/phat $PHAT_COMMIT"; do \
        set -- $spec; git init -q $1 && git -C $1 fetch -q --depth 1 $2 $3 && git -C $1 checkout -q FETCH_HEAD; \
    done

COPY drivers /opt/drivers
RUN GUDHI_INC=$(for d in /opt/third_party/gudhi/src/*/include; do printf -- "-I%s " "$d"; done) \
    && g++ -O3 -DNDEBUG -std=c++20 -I/opt/drivers $GUDHI_INC /opt/drivers/gudhi_zz.cpp -o /usr/local/bin/gudhi_zz \
    && g++ -O3 -DNDEBUG -std=c++20 -I/opt/drivers -I/opt/third_party/fzz -I/opt/third_party/phat/include \
           /opt/drivers/fzz_zz.cpp /opt/third_party/fzz/fzz.cpp -o /usr/local/bin/fzz_zz \
    && printf '{"gudhi": "%s", "fzz": "%s", "phat": "%s", "gxx": "%s"}\n' \
           "$GUDHI_COMMIT" "$FZZ_COMMIT" "$PHAT_COMMIT" "$(g++ -dumpfullversion)" > /opt/third_party/versions.json

WORKDIR /work
