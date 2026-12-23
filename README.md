# 🧱 OpenBrick-AI

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Leandro-SM/openbrick-ai/blob/main/notebooks/OpenBrick_AI_Colab.ipynb)
[![CI](https://github.com/Leandro-SM/openbrick-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Leandro-SM/openbrick-ai/actions/workflows/ci.yml)
[![Python >=3.10](https://img.shields.io/badge/python-%3E%3D3.10-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**OpenBrick-AI** (`openbrick-ai`) é uma suíte open-source de **IA aplicada, Governança LGPD e Automação para Databricks SQL Warehouses**, projetada para rodar em **1 clique no Google Colab**, localmente com **Gradio**, via **CLI** ou via **Docker** — com **Zero Model-Serving DBUs**.

> **Por que Zero Model-Serving DBUs?**
> Em vez de pagar endpoints gerenciados de Model Serving ou `ai_query()` serverless no Databricks para classificar textos, mascarar dados pessoais ou gerar documentação de catálogo, o OpenBrick-AI lê os dados via SQL Warehouse (ou no Sandbox Offline integrado) e executa inferência em lote no **Google Colab (CPU/GPU gratuita)**, **Gemini**, **Ollama / OpenAI-Compatible** ou no motor determinístico **`smart-offline`**.

---

## ✨ Funcionalidades Principais

### 1. 🔍 Explorer SQL & Lakehouse (`warehouse.py` + Aba 1)
- Conexão unificada com **Databricks SQL Warehouse** (`databricks-sql-connector` + REST API `/api/2.1/jobs/runs/list`) ou **Demo Lakehouse Sandbox** em SQLite em memória (`gold_support_tickets`, `silver_customers_crm`, `gold_finops_dbu_usage`).
- **SQL Guardrails (`read_only=True` por padrão)**: bloqueia `DROP`, `TRUNCATE`, `DELETE`, `UPDATE`, `INSERT`, `MERGE`, `ALTER`, `CREATE`, `GRANT` e comandos encadeados antes mesmo de enviar ao warehouse.
- Visualização de schema por tabela, execução de consultas e exportação direta para **CSV** e **Excel (`.xlsx`)**.

### 2. 🧪 Tabelas de Teste & Dados Sintéticos com IA (`test_data.py` + Aba 2)
- **Criação e população automática em 1 clique**: descreva em linguagem natural o cenário que deseja simular (ex.: *"Quero simular um CSAT de atendimentos de médico com especialidade, tempo de espera, nota de 1 a 5 e comentário do paciente"*) e o OpenBrick-AI projeta o schema, aplica comentários do Unity Catalog, gera linhas sintéticas realistas em `pt-BR` e grava automaticamente no seu **Databricks SQL Warehouse** (ou no **Sandbox Offline**).
- **Conexão e população de tabelas existentes**: selecione qualquer tabela já existente no seu catálogo Databricks (`existing_table`), descreva o cenário desejado e o gerador inspeciona as colunas/tipos reais e insere novos registros compatíveis (respeitando a sequência de IDs existentes).
- **Presets prontos de negócio** (`TEST_TABLE_PRESETS`): `medical_csat` (CSAT de Atendimentos Médicos), `ecommerce_orders` (Pedidos de E-commerce), `financial_pix_fraud` (Transações PIX & Antifraude), `hr_people_analytics` (Clima & eNPS de RH) e `custom` (qualquer domínio livre).
- **Integração imediata com toda a suíte**: assim que criada, a tabela fica disponível para consultas SQL, classificação de sentimento/triagem no **Batch AI Studio**, varredura de dados pessoais na aba **Governança & LGPD** e gráficos executivos em **Relatórios No-Code**.

### 3. ⚡ Batch AI Studio (`batch_ai.py` + Aba 3)
- Alternativa aberta ao `ai_query()` com processamento paralelo configurável (`max_workers`).
- Presets prontos:
  - `ticket_triage`: classificação de categoria, urgência (`CRITICAL` | `HIGH` | `NORMAL`), sentimento e ação recomendada.
  - `sentiment_analysis`: polaridade e score de confiança.
  - `pii_redaction`: detecção e mascaramento automático de **CPF**, **E-mail** e **Telefone**.
  - `custom_prompt`: templates dinâmicos com placeholders `{{nome_da_coluna}}`.
- Geração automática de instruções SQL para **Write-Back** no Lakehouse com suporte a **Dry-Run** (simulação segura antes de aplicar).
- Telemetria em tempo real de tokens estimados e economia de DBUs em USD.

### 4. 🛡️ Governança, Unity Catalog & LGPD (`governance.py` + Aba 4)
- Auditoria multi-tabela automatizada com cálculo de percentual de nulos (`Null %`), cardinalidade (`Distinct`) e descrições semânticas geradas por IA.
- **Scanner de PII / LGPD**: identifica padrões de `CPF_BR`, `CNPJ_BR`, `EMAIL`, `PHONE_BR`, `IPV4` e heurísticas de nomes sensíveis (`cpf`, `email`, `telefone`, `salario`, `token`, `senha`).
- Exporta **Dicionário de Dados em Markdown**, **Diagrama ER em Mermaid** e **DDL para Unity Catalog** (`COMMENT ON TABLE`, `COMMENT ON COLUMN`, `SET TAGS ('pii' = '...')`), aplicável com modo **Dry-Run**.

### 5. 📊 Automações, FinOps & Job Failure Doctor (`automations.py` + Aba 5)
- **Relatórios Executivos No-Code (`BusinessReportBuilder`)**: equipes de Operações, Finanças, RH e Comercial selecionam tabela, dimensão, métrica, agregação (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`) e filtro opcional — gerando SQL seguro, gráfico interativo **Plotly** e resumo executivo em Markdown.
- **Job Failure Doctor (`JobFailureDoctor`)**: analisa runs recentes com falha no Databricks (ou logs customizados colados pelo usuário), identifica a causa raiz (ex.: `OutOfMemoryError`, *data skew*, *schema drift*) e recomenda correções PySpark/SQL + otimizações FinOps.
- **Webhooks & Playbooks (`WebhookDispatcher` + `export_playbook_bundle`)**: dispara ou simula (`dry_run=True`) alertas formatados para **Power Automate**, **Microsoft Teams**, **Slack**, **Discord** ou webhook genérico, além de exportar bundles prontos em **YAML + Python**.

---

## 🏗️ Visão Geral da Arquitetura

```text
+-----------------------------------------------------------------------------+
|                        Camadas de Entrada (pt-BR)                           |
|   [ Google Colab (1-Click) ]   [ Gradio Web UI (app.py) ]   [ CLI (openbrick) ] |
+---------------------------------------+-------------------------------------+
                                        |
                                        v
+-----------------------------------------------------------------------------+
|                        Orquestração & Automação                             |
|  - TestTableGenerator (test_data.py): criação e população de tabelas IA     |
|  - BatchAIRunner (batch_ai.py): triagem, sentimento, redação PII, writeback |
|  - GovernanceAuditor (governance.py): Unity Catalog DDL, Mermaid, LGPD      |
|  - BusinessReportBuilder / JobFailureDoctor / WebhookDispatcher (automations.py) |
+-------------------+-----------------------------------+---------------------+
                    |                                   |
                    v                                   v
+-----------------------------------+   +-------------------------------------+
|     Camada de Dados & Guardrails  |   |     Camada LLM (Zero Serving DBU)   |
|  warehouse.py (create_client)     |   |  llm.py (LLMEngine)                 |
|  ├─ DatabricksWarehouseClient     |   |  ├─ smart-offline (determinístico)  |
|  │  (databricks-sql-connector)    |   |  ├─ gemini (Google GenAI SDK)       |
|  └─ DemoLakehouseClient (SQLite)  |   |  ├─ openai-compatible (Ollama/OpenAI)|
|  + SQLGuardrailError (read-only)  |   |  └─ colab-local-gpu (Transformers)  |
+-----------------------------------+   +-------------------------------------+
```

### Estrutura do Repositório

```text
openbrick-ai/
├── app.py                              # Entrypoint da interface Gradio
├── pyproject.toml                      # Metadados do pacote, extras e CLI `openbrick`
├── Dockerfile                          # Container pronto para produção/cloud
├── docker-compose.yml                  # Orquestração local na porta 7860
├── .env.example                        # Modelo de variáveis de ambiente
├── notebooks/
│   └── OpenBrick_AI_Colab.ipynb        # Notebook 1-Click para Google Colab
├── src/openbrick_ai/
│   ├── __init__.py                     # API pública do pacote
│   ├── warehouse.py                    # Conexão Databricks + Demo Lakehouse + Guardrails
│   ├── llm.py                          # Motor LLM multi-provedor com fallback offline
│   ├── test_data.py                    # Criação e população automática de tabelas de teste
│   ├── batch_ai.py                     # Operações Batch AI e SQL de write-back
│   ├── governance.py                   # Auditoria Unity Catalog, Mermaid ER e scanner LGPD
│   ├── automations.py                  # Relatórios No-Code, Job Doctor, Webhooks e Playbooks
│   ├── ui.py                           # Interface multi-abas Gradio em pt-BR
│   └── cli.py                          # CLI completa (`openbrick`)
└── tests/                              # Suíte de testes automatizados 100% offline (pytest)
```

---

## 🚀 Guia de Início Rápido

### Opção 1: Google Colab (1 Clique — Sem Instalação Local)

1. Clique no botão **Open in Colab** abaixo (ou no topo deste README):
   [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Leandro-SM/openbrick-ai/blob/main/notebooks/OpenBrick_AI_Colab.ipynb)
2. Execute as células em sequência.
3. Opcionalmente, adicione `DATABRICKS_HOST`, `DATABRICKS_HTTP_PATH`, `DATABRICKS_TOKEN` e `GEMINI_API_KEY` nos **Secrets do Colab**. Sem secrets, o notebook inicia automaticamente no **Modo Sandbox Offline**.

### Opção 2: Execução Local com Python & Gradio

```bash
git clone https://github.com/Leandro-SM/openbrick-ai.git
cd openbrick-ai

python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1

pip install -e ".[ui,dev]"
python app.py
```

Acesse no navegador: `http://localhost:7860`

> Para conectar ao Databricks SQL Warehouse e provedores Gemini/OpenAI, instale os extras completos:
> `pip install -e ".[ui,databricks,ai]"`

### Opção 3: Linha de Comando (`openbrick` CLI)

```bash
# Versão e status da conexão/LLM em JSON
openbrick --version
openbrick status --json

# Demonstração completa offline ponta a ponta
openbrick demo

# Criar e popular automaticamente uma tabela sintética de CSAT médico (ou use --dry-run para prévia)
openbrick seed --prompt "Quero simular um CSAT de atendimentos de médico" --table csat_atendimentos_medicos --rows 15
openbrick seed --existing-table gold_support_tickets --prompt "Novos chamados críticos de pipeline" --rows 5 --dry-run

# Consultar tabelas no Sandbox (com SQL Guardrail ativo)
openbrick query --sql "SELECT ticket_id, department, status FROM gold_support_tickets" --limit 5

# Executar Batch AI em lote
openbrick batch --sql "SELECT ticket_id, raw_message FROM gold_support_tickets" --column raw_message --preset ticket_triage --max-rows 5

# Auditar governança e detectar PII/LGPD
openbrick audit --tables gold_support_tickets,silver_customers_crm --sample-size 50

# Gerar relatório executivo No-Code e diagnosticar jobs com falha
openbrick report --table gold_finops_dbu_usage --group-by workload_type --metric estimated_cost_usd --agg SUM
openbrick doctor

# Subir a interface visual Gradio pela CLI
openbrick ui --port 7860
```

### Opção 4: Docker & Docker Compose

```bash
cp .env.example .env
docker compose up --build
```

A interface ficará disponível em `http://localhost:7860`.

---

## ⚙️ Configuração e Segurança

Copie `.env.example` para `.env` para configurar credenciais sem versionar segredos:

| Variável | Descrição | Padrão |
| :--- | :--- | :--- |
| `OPENBRICK_DEMO_MODE` | Ativa o Sandbox SQLite offline (`true`/`false`) | `true` |
| `OPENBRICK_READ_ONLY` | Bloqueia SQL destrutivo/escrita no Explorer e CLI | `true` |
| `DATABRICKS_HOST` | Hostname do workspace Databricks | `""` |
| `DATABRICKS_HTTP_PATH` | Caminho HTTP do SQL Warehouse | `""` |
| `DATABRICKS_TOKEN` | Personal Access Token (`dapi...`) | `""` |
| `DATABRICKS_CATALOG` | Catálogo padrão no Unity Catalog | `main` |
| `DATABRICKS_SCHEMA` | Schema padrão | `default` |
| `OPENBRICK_LLM_PROVIDER` | `smart-offline`, `gemini`, `openai-compatible`, `colab-local-gpu` | `smart-offline` |
| `GEMINI_API_KEY` | Chave da API Google Gemini (opcional) | `""` |
| `OPENAI_API_KEY` | Chave OpenAI / endpoint compatível (opcional) | `""` |
| `OPENBRICK_WEBHOOK_URL` | URL padrão para disparo de webhooks | `""` |
| `OPENBRICK_PORT` | Porta do servidor Gradio local | `7860` |

### Testes Automatizados (100% Offline)

```bash
pytest -v
```

Todos os testes rodam integralmente offline utilizando `DemoLakehouseClient` e `smart-offline`, validando `warehouse`, `llm`, `batch_ai`, `governance`, `automations`, `ui`, `cli`, notebook Colab e arquivos de configuração.

---

## 📄 Licença & Autor

Distribuído sob a licença **MIT**. Consulte o arquivo [LICENSE](LICENSE) para mais detalhes.

Desenvolvido por **Leandro Medeiros** ([@Leandro-SM](https://github.com/Leandro-SM)).
