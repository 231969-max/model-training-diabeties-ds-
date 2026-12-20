# Ansible control node. It reaches the application containers through the Docker socket.
FROM python:3.12-slim
COPY --from=docker:29-cli /usr/local/bin/docker /usr/local/bin/docker
RUN pip install --no-cache-dir ansible-core==2.19.4 \
 && ansible-galaxy collection install community.docker:4.8.1 community.general:11.4.0
ENV ANSIBLE_CONFIG=/ansible/ansible.cfg ANSIBLE_LOCAL_TEMP=/tmp/ansible
WORKDIR /ansible
ENTRYPOINT ["ansible-playbook"]
CMD ["install_monitoring.yml"]
