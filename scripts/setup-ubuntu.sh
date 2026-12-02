#!/usr/bin/env bash
# setup-ubuntu.sh — Instalação dos pré-requisitos do projeto PAA RAG (Ubuntu 26.04 LTS)
# Cobre os passos 1 ao 4: Docker Engine + Compose, Ollama nativo, configuração do Ollama
# para acesso pelos containers Docker, e download dos modelos.
#
# Uso:
#   chmod +x scripts/setup-ubuntu.sh
#   ./scripts/setup-ubuntu.sh
#
# Pode ser executado como usuário normal (com sudo) ou via sudo.
# Em caso de execução com sudo, o usuário alvo para o grupo docker é $SUDO_USER.

set -euo pipefail

# ─── Configuração ────────────────────────────────────────────────────────────
OLLAMA_LLM_MODEL="${OLLAMA_LLM_MODEL:-qwen2.5:0.5b}"
OLLAMA_EMBEDDING_MODEL="${OLLAMA_EMBEDDING_MODEL:-nomic-embed-text}"
OLLAMA_HOST_BIND="${OLLAMA_HOST_BIND:-0.0.0.0:11434}"
TARGET_USER="${SUDO_USER:-${USER:-$(id -un)}}"

# ─── Helpers ─────────────────────────────────────────────────────────────────
log()  { printf '\n\033[1;34m[setup]\033[0m %s\n' "$*"; }
ok()   { printf '\033[1;32m[ok]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[aviso]\033[0m %s\n' "$*"; }
die()  { printf '\033[1;31m[erro]\033[0m %s\n' "$*" >&2; exit 1; }

need_cmd() { command -v "$1" >/dev/null 2>&1; }

require_sudo() {
  if ! need_cmd sudo; then
    die "sudo não encontrado. Execute como root ou instale sudo."
  fi
  # Solicita credenciais sudo antecipadamente (se necessário).
  sudo -v
  # Mantém o sudo ativo enquanto o script roda.
  while true; do sudo -n true; sleep 60; kill -0 "$$" || exit; done 2>/dev/null &
}

check_os() {
  if [[ -r /etc/os-release ]]; then
    # shellcheck disable=SC1091
    . /etc/os-release
    log "Sistema detectado: ${PRETTY_NAME:-Linux}"
    if [[ "${ID:-}" != "ubuntu" ]]; then
      warn "Este script foi escrito para Ubuntu 26.04 LTS; sistema detectado: ${ID:-desconhecido}. Continuando mesmo assim."
    fi
  else
    warn "/etc/os-release não encontrado; não foi possível confirmar o sistema."
  fi
}

wait_for_ollama() {
  local url="http://localhost:11434/api/tags"
  local retries=30
  local delay=2
  log "Aguardando Ollama responder em ${url} ..."
  for ((i=1; i<=retries; i++)); do
    if curl -fsS "$url" >/dev/null 2>&1; then
      ok "Ollama está respondendo."
      return 0
    fi
    sleep "$delay"
  done
  die "Ollama não respondeu após $((retries * delay))s."
}

# ─── Passo 1: Docker Engine + Compose ────────────────────────────────────────
step1_docker() {
  log "Passo 1/4 — Instalando Docker Engine + Compose plugin"

  sudo apt-get update
  sudo apt-get install -y ca-certificates curl git

  if need_cmd docker && docker compose version >/dev/null 2>&1; then
    ok "Docker e Compose já instalados: $(docker --version | head -n1)"
  else
    sudo install -m 0755 -d /etc/apt/keyrings
    sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
    sudo chmod a+r /etc/apt/keyrings/docker.asc

    local arch codename
    arch="$(dpkg --print-architecture)"
    # shellcheck disable=SC1091
    codename="$(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")"
    [[ -n "$codename" ]] || die "Não foi possível determinar o codename do Ubuntu."

    echo \
      "deb [arch=${arch} signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${codename} stable" | \
      sudo tee /etc/apt/sources.list.d/docker.list >/dev/null

    sudo apt-get update
    sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

    ok "Docker instalado: $(docker --version | head -n1)"
  fi

  # Habilita e inicia o serviço Docker.
  sudo systemctl enable --now docker

  # Adiciona usuário ao grupo docker (efetivo após novo login).
  if id -nG "$TARGET_USER" | grep -qw docker; then
    ok "Usuário '${TARGET_USER}' já está no grupo docker."
  else
    sudo usermod -aG docker "$TARGET_USER"
    warn "Usuário '${TARGET_USER}' adicionado ao grupo docker. Faça logout/login (ou execute 'newgrp docker') para usar docker sem sudo."
  fi

  docker compose version
  ok "Passo 1 concluído."
}

# ─── Passo 2: Ollama nativo ──────────────────────────────────────────────────
step2_ollama() {
  log "Passo 2/4 — Instalando Ollama nativo"

  if need_cmd ollama; then
    ok "Ollama já instalado: $(ollama --version 2>/dev/null || echo 'versão desconhecida')"
  else
    curl -fsSL https://ollama.com/install.sh | sh
    ok "Ollama instalado."
  fi

  sudo systemctl enable --now ollama
  wait_for_ollama
  ok "Passo 2 concluído."
}

# ─── Passo 3: Ollama acessível pelos containers Docker ───────────────────────
step3_ollama_docker_access() {
  log "Passo 3/4 — Configurando Ollama para escutar em ${OLLAMA_HOST_BIND}"

  local override_dir="/etc/systemd/system/ollama.service.d"
  local override_file="${override_dir}/override.conf"
  local tmp_file
  tmp_file="$(mktemp)"

  cat >"$tmp_file" <<EOF
[Service]
Environment="OLLAMA_HOST=${OLLAMA_HOST_BIND}"
EOF

  sudo mkdir -p "$override_dir"

  if sudo test -f "$override_file" && sudo cmp -s "$tmp_file" "$override_file"; then
    ok "Override do Ollama já está configurado."
    rm -f "$tmp_file"
  else
    sudo cp "$tmp_file" "$override_file"
    rm -f "$tmp_file"
    sudo systemctl daemon-reload
    sudo systemctl restart ollama
    ok "Override aplicado e Ollama reiniciado."
  fi

  wait_for_ollama

  warn "O Ollama ficará acessível em ${OLLAMA_HOST_BIND}. Restrinja a porta 11434 no firewall se a máquina estiver exposta à rede."
  ok "Passo 3 concluído."
}

# ─── Passo 4: Baixar modelos ─────────────────────────────────────────────────
step4_models() {
  log "Passo 4/4 — Baixando modelos Ollama"
  log "LLM: ${OLLAMA_LLM_MODEL} | Embeddings: ${OLLAMA_EMBEDDING_MODEL}"

  wait_for_ollama

  ollama pull "$OLLAMA_LLM_MODEL"
  ollama pull "$OLLAMA_EMBEDDING_MODEL"

  echo
  ollama list
  ok "Passo 4 concluído."
}

# ─── Main ────────────────────────────────────────────────────────────────────
main() {
  log "Iniciando setup do PAA RAG (passos 1-4)"
  check_os
  require_sudo

  step1_docker
  step2_ollama
  step3_ollama_docker_access
  step4_models

  cat <<'EOF'

══════════════════════════════════════════════════════════════════════════════
Setup concluído (passos 1-4).

Próximos passos (no diretório do projeto):
  # Demo local rápida (recomendado na primeira execução)
  docker compose -f docker-compose.yml -f docker-compose.local.yml up -d --build
  docker compose -f docker-compose.yml -f docker-compose.local.yml ps

  # Ingestão + teste
  curl -s http://localhost:5000/dataset/inspect | python3 -m json.tool
  curl -i -X POST http://localhost:5000/ingest/w2v
  curl -s http://localhost:5000/ingest/status | python3 -m json.tool
  # quando status == "done":
  curl -i -X POST http://localhost:5000/ingest/index
  curl -s http://localhost:5000/ingest/status | python3 -m json.tool

  # Chat
  curl -s -X POST http://localhost:5000/chat \
    -H 'Content-Type: application/json' \
    -d '{"message":"Qual é o assunto dos trechos recuperados?","using":"sentence"}' | python3 -m json.tool

Se o docker foi instalado agora, faça logout/login (ou 'newgrp docker') antes de subir os containers.
══════════════════════════════════════════════════════════════════════════════
EOF
}

main "$@"