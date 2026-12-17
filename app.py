"""
CrisisAdapt: web demo (Flask). Run `python app.py` and open http://127.0.0.1:5001.
"""
import os

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

import config
from api.routes import api_bp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def create_app():
    app = Flask(__name__,
                template_folder=os.path.join(BASE_DIR, 'web', 'templates'),
                static_folder=os.path.join(BASE_DIR, 'web', 'static'))

    app.config['SECRET_KEY'] = os.environ.get('CRISISADAPT_SECRET_KEY') or os.urandom(32).hex()
    # Larger request bodies are refused with HTTP 413 before they are read.
    app.config['MAX_CONTENT_LENGTH'] = config.MAX_REQUEST_BYTES

    app.register_blueprint(api_bp)

    @app.errorhandler(HTTPException)
    def _api_errors_as_json(exc):
        """Errors outside the blueprint's routes (unknown URL, body too large)
        reach API clients as JSON, like the blueprint's own errors."""
        if request.path.startswith('/api/'):
            return jsonify({'error': exc.description}), exc.code
        return exc

    @app.route('/')
    def index():
        return render_template('index.html')

    return app


app = create_app()


if __name__ == '__main__':
    print(f"""
=======================================
  CrisisAdapt: crisis preparedness checklists
=======================================

  Server address: http://{config.HOST}:{config.PORT}
  Model (optional): {config.LLM_MODEL} at {config.LLM_BASE_URL}
  Without a reachable model every stage runs on its rules.

  Pages:
  - Dashboard: enter a crisis and get its checklist
  - Checklist: ranked checklist, warnings, action plan, comparison with past crises
  - Stored crises: list of the compiled database and of the crises entered here

=======================================
    """)

    app.run(host=config.HOST, port=config.PORT, debug=config.DEBUG)
