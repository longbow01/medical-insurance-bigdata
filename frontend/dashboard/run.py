#!/usr/bin/env python3
"""Launch script for Flask app without debug reloader."""
import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '.')

os.environ['FLASK_DEBUG'] = '0'
os.environ['WERKZEUG_DEBUG_PIN'] = 'off'

from app import app
app.debug = False
app.config['DEBUG'] = False

from werkzeug.serving import run_simple
run_simple('0.0.0.0', 5050, app, use_reloader=False, use_debugger=False, threaded=True)
