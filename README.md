# MXcomp — Plataforma de Búsqueda Conversacional con IA (Etapa 1)

Base funcional, modular y escalable para el asesor de compras conversacional **Alonso** en **MXcomp**.

En esta **Etapa 1** se establece la arquitectura completa entre frontend (React + TypeScript + Vite) y backend (FastAPI + Pydantic), con el agente coordinador central, contratos compartidos y el primer módulo especializado (`phones`), sin integrar todavía modelos de IA ni proveedores externos de productos.

---

## Estructura del proyecto

```text
.
├── backend/
│   ├── app/
│   │   ├── main.py                       # App FastAPI, CORS y cableado de dependencias
│   │   ├── api/chat.py                   # Endpoints HTTP (/api/chat, /api/chat/welcome)
│   │   ├── core/
│   │   │   ├── config.py                 # Configuración por variables de entorno
│   │   │   └── session.py                # Almacén en memoria de sesiones
│   │   ├── orchestrator/
│   │   │   ├── coordinator.py            # Agente coordinador central
│   │   │   ├── product_classifier.py     # Clasificador de categorías comerciales
│   │   │   ├── module_router.py          # Registro y enrutamiento de módulos
│   │   │   └── conversation_flow.py      # Mensajes de bienvenida y categorías no activas
│   │   ├── modules/
│   │   │   ├── base.py                   # Interfaz base ProductModuleAgent
│   │   │   └── phones/                   # Módulo especializado de celulares
│   │   │       ├── agent.py
│   │   │       ├── schemas.py
│   │   │       ├── conversation/responder.py
│   │   │       ├── product/catalog_spec.py
│   │   │       └── search/strategy.py
│   │   └── shared/
│   │       ├── product_schema.py         # Contrato ProductItem reutilizable
│   │       └── response_schema.py        # Contratos ChatRequest, ModuleRequest, AgentResponse
│   ├── tests/                            # Pruebas automatizadas con Pytest
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── components/                   # Header, TipBanner, ChatBubble, TypingIndicator, etc.
│   │   ├── hooks/useChat.ts              # Estado de conversación y comunicación con API
│   │   ├── pages/ChatPage.tsx            # Vista principal fiel a la referencia visual
│   │   ├── services/chatApi.ts           # Cliente HTTP hacia FastAPI
│   │   ├── styles/global.css             # Estilos responsivos
│   │   └── types/chat.ts                 # Tipos TypeScript alineados con Pydantic
│   ├── package.json
│   ├── vite.config.ts
│   └── .env.example
├── .gitignore
└── README.md
```

---

## Requisitos previos

- **Python** 3.12+ (o `uv`)
- **Node.js** 20+ y **npm**

---

## Instalación y ejecución

### 1. Backend (FastAPI)

```powershell
cd backend
cp .env.example .env
uv venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Endpoints disponibles:
- `GET http://127.0.0.1:8000/health`
- `GET http://127.0.0.1:8000/api/chat/welcome`
- `POST http://127.0.0.1:8000/api/chat`

### 2. Frontend (React + Vite)

```powershell
cd frontend
cp .env.example .env
npm install
npm run dev
```

Abrir en el navegador: `http://127.0.0.1:5173` (o `http://localhost:5173`).

---

## Ejecutar pruebas

### Backend (Pytest)

```powershell
cd backend
.\.venv\Scripts\pytest -v
```

### Frontend (TypeScript + build de producción)

```powershell
cd frontend
npm run build
```

---

## Cómo agregar una nueva categoría en el futuro

La arquitectura está desacoplada para incorporar categorías como `computers`, `electric_motorcycles`, `accessories` o `smart_tv` sin modificar el módulo `phones` ni la lógica interna del coordinador:

1. **Crear el paquete del módulo** en `backend/app/modules/<categoria>/` (por ejemplo `computers/`) implementando una clase que herede de `ProductModuleAgent` (`app/modules/base.py`) con su propiedad `category` y método `handle(request: ModuleRequest) -> AgentResponse`.
2. **Definir sus subcomponentes internos** (`schemas.py`, `conversation/`, `product/`, `search/`) usando los contratos comunes de `app/shared/`.
3. **Registrar la instancia en `ModuleRouter`** dentro de `build_coordinator()` en `backend/app/main.py`:
   ```python
   router = ModuleRouter(
       modules=[
           PhonesModuleAgent(),
           ComputersModuleAgent(),
       ]
   )
   ```
4. **Verificar las palabras clave** de la categoría en `backend/app/orchestrator/product_classifier.py` (si es una categoría nueva fuera de las ya contempladas).

