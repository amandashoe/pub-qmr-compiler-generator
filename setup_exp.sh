#!/bin/bash
docker build --platform linux/amd64 -f chtc/Dockerfile -t amxu/scmr:$1 .
docker push amxu/scmr:$1
sed -i '' "4s|.*|docker_image = amxu/scmr:$1|" chtc/scmr.sub
uv run chtc/gen_args.py
mv scmr.args chtc
scp -r chtc/logs chtc/gen_args.py chtc/runner.py chtc/scmr.args chtc/scmr.sub chtc/scmr.sh $CHTC:/home/axu44/scmr/$2
