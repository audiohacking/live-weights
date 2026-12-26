# live-weights panel. It runs next to the Gufo container in one pod and shares
# its process and network namespaces, so it can read /proc/<gufo pid>/mem and
# reach the model on 127.0.0.1:8091. See docker/README.md.
FROM docker.io/library/python:3.12-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends gdb gcc libc6-dev iptables iproute2 procps \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# The panel's Trace and Pulse tabs start helpers with systemd-run, which a
# container does not have. These shims run the helper directly, without the
# resource limits. The Agent sandbox ("cage") is refused: it needs real systemd.
COPY docker/systemd-run docker/systemctl docker/gdb /usr/local/bin/
RUN chmod 755 /usr/local/bin/systemd-run /usr/local/bin/systemctl /usr/local/bin/gdb

# The repository is bind-mounted here at run time, so code and results
# (pulse/, trace/cache/, edicoes/...) stay in your checkout.
WORKDIR /opt/live-weights
CMD ["python", "-u", "live_weights_server.py"]
