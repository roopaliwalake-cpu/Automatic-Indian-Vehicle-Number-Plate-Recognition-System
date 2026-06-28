from flask import (
    Flask,
    jsonify,
    render_template,
    request,
    session,
    redirect,
    url_for
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from datetime import datetime
import os
import traceback
from plate_utils import find_indian_plate_candidates, normalize_indian_plate

PLATE_NOT_FOUND = "Plate Not Found"
ALLOWED_IMAGE_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "bmp"}

app = Flask(__name__)

# 🔐 Secret key
app.secret_key = "anpr_secret_key"


# ---------------- DATABASE CONNECTION ----------------

def get_db_connection():

    import mysql.connector

    db = mysql.connector.connect(
        host="localhost",
        user="root",
        password="Root@123",
        database="numberplate_db"
    )

    return db, db.cursor()


def allowed_image(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_IMAGE_EXTENSIONS
    )



def render_plate_result(plate):

    plate = normalize_indian_plate(plate)

    if not plate:

        plate = PLATE_NOT_FOUND

    return render_template(
        "result.html",
        plate=plate,
        plate_found=plate != PLATE_NOT_FOUND,
        lang=session.get('lang', 'en')
    )




# ---------------- LANGUAGE ----------------

@app.route('/set_language/<lang>')
def set_language(lang):

    session['lang'] = lang

    return redirect(request.referrer or '/')


# ---------------- SIGNUP ----------------

@app.route('/signup', methods=['GET', 'POST'])
def signup():

    if request.method == 'POST':

        name = request.form['name']
        email = request.form['email']
        password = request.form['password']

        hashed_password = generate_password_hash(password)

        try:

            db, cursor = get_db_connection()

            cursor.execute("""
                INSERT INTO users
                (name, email, password)
                VALUES (%s, %s, %s)
            """, (
                name,
                email,
                hashed_password
            ))

            db.commit()

            cursor.close()
            db.close()

            return redirect('/login')

        except Exception as e:

            return f"Signup Error: {e}"

    return render_template("signup.html")


# ---------------- LOGIN ----------------

@app.route('/login', methods=['GET', 'POST'])
def login():

    if request.method == 'POST':

        email = request.form['email']
        password = request.form['password']

        db, cursor = get_db_connection()

        cursor.execute(
            "SELECT * FROM users WHERE email=%s",
            (email,)
        )

        user = cursor.fetchone()

        cursor.close()
        db.close()

        if user and check_password_hash(user[3], password):

            session['user_id'] = user[0]
            session['user_name'] = user[1]

            return redirect('/')

        else:

            return render_template(
                "login.html",
                error="Invalid Email or Password"
            )

    return render_template("login.html")


# ---------------- LOGOUT ----------------

@app.route('/logout')
def logout():

    session.clear()

    return redirect('/login')


# ---------------- HOME ----------------

@app.route('/')
def home():

    # 🔐 Login required
    if 'user_id' not in session:
        return redirect('/login')

    if 'lang' not in session:
        session['lang'] = 'en'

    return render_template(
        "index.html",
        lang=session['lang'],
        user_name=session.get('user_name')
    )


# ---------------- RESULT PAGE ----------------

@app.route('/search_result')
def search_result():

    if 'user_id' not in session:
        return redirect('/login')

    return render_plate_result(request.args.get("plate", ""))


# ---------------- MANUAL SEARCH ----------------

@app.route('/search', methods=['POST'])
def search():

    if 'user_id' not in session:
        return redirect('/login')

    return render_plate_result(request.form.get('plate', ''))


# ---------------- IMAGE DETECTION ----------------

@app.route('/api/recognize', methods=['POST'])
def recognize_upload():

    try:

        import cv2
        import numpy as np
        from live_anpr import recognize_plate_from_frame

        print("\nAPI CALLED SUCCESSFULLY\n")

        # Get uploaded image
        file = request.files.get("image")

        if not file or file.filename == "":

            print("No image uploaded")

            return jsonify({
                "ok": False,
                "plate": PLATE_NOT_FOUND,
                "message": "No image uploaded"
            }), 400

        if not allowed_image(file.filename):
            return jsonify({
                "ok": False,
                "plate": PLATE_NOT_FOUND,
                "message": "Upload a JPG, PNG, WEBP, or BMP image"
            }), 400

        # Convert image
        file_bytes = np.frombuffer(
            file.read(),
            np.uint8
        )

        frame = cv2.imdecode(
            file_bytes,
            cv2.IMREAD_COLOR
        )

        if frame is None:

            print("Image decode failed")

            return jsonify({
                "ok": False,
                "plate": PLATE_NOT_FOUND,
                "message": "Could not read the uploaded image"
            }), 400

        # OCR Recognition
        plate = recognize_plate_from_frame(frame)

        
        print("\nFINAL OCR RESULT:", plate)

        normalized_plate = normalize_indian_plate(
            plate,
            require_four_digit_number=True
        )

        if not normalized_plate:
            candidates = find_indian_plate_candidates(
                plate,
                require_four_digit_number=True
            )
            normalized_plate = candidates[0] if candidates else ""

        plate = normalized_plate or PLATE_NOT_FOUND





        # Create folder
        if not os.path.exists("images"):
            os.makedirs("images")

        # Save uploaded image
        safe_plate = plate.replace(" ", "_")
        image_path = f"images/{safe_plate}_{int(datetime.now().timestamp())}.jpg"

        cv2.imwrite(
            image_path,
            frame
        )

        if plate != PLATE_NOT_FOUND:
            try:
                db, cursor = get_db_connection()
                cursor.execute("""
                    INSERT INTO detections
                    (vehicle_number, image_path, detected_time)
                    VALUES (%s, %s, %s)
                """, (
                    plate,
                    image_path,
                    datetime.now()
                ))
                db.commit()
                cursor.close()
                db.close()
            except Exception as e:
                print("DATABASE ERROR:", e)

        return jsonify({
            "ok": plate != PLATE_NOT_FOUND,
            "plate": plate,
            "message": (
                "Indian number plate detected"
                if plate != PLATE_NOT_FOUND
                else "Only Indian number plates are supported"
            )
        })

    except Exception as e:

        print("\nUPLOAD ERROR:", e)
        traceback.print_exc()

        with open("recognition_error.log", "a", encoding="utf-8") as log_file:
            log_file.write(f"\n[{datetime.now()}] Upload recognition failed\n")
            log_file.write(traceback.format_exc())

        return jsonify({
            "ok": False,
            "plate": PLATE_NOT_FOUND,
            "message": str(e)
        }), 500







# ---------------- CAMERA DETECTION ----------------

@app.route('/capture', methods=['POST'])
def capture():

    if 'user_id' not in session:
        return redirect('/login')

    return render_template(
        "result.html",
        plate=PLATE_NOT_FOUND,
        plate_found=False,
        lang=session.get('lang', 'en')
    )


# ---------------- VEHICLE DETAILS ----------------

@app.route('/vehicle/<plate>')
def vehicle_details(plate):

    if 'user_id' not in session:
        return redirect('/login')

    db, cursor = get_db_connection()

    plate = normalize_indian_plate(plate)

    if not plate:
        return render_plate_result("")

    cursor.execute(
        "SELECT * FROM vehicles WHERE REPLACE(vehicle_number,' ','')=%s",
        (plate,)
    )

    vehicle = cursor.fetchone()

    cursor.close()
    db.close()

    if not vehicle:
        return "Vehicle not found"

    return render_template(
        "vehicle.html",
        vehicle=vehicle,
        plate=plate,
        lang=session.get('lang', 'en')
    )


# ---------------- OWNER DETAILS ----------------

@app.route('/owner/<plate>')
def owner_details(plate):

    if 'user_id' not in session:
        return redirect('/login')

    db, cursor = get_db_connection()

    plate = normalize_indian_plate(plate)

    if not plate:
        return render_plate_result("")

    cursor.execute("""
        SELECT owners.owner_name,
               owners.phone,
               owners.email,
               owners.address
        FROM vehicles
        JOIN owners
        ON vehicles.owner_id = owners.owner_id
        WHERE REPLACE(vehicles.vehicle_number,' ','')=%s
    """, (plate,))

    owner = cursor.fetchone()

    cursor.close()
    db.close()

    if not owner:
        return "Owner details not found"

    return render_template(
        "owner.html",
        owner=owner,
        plate=plate,
        lang=session.get('lang', 'en')
    )


# ---------------- HISTORY ----------------

@app.route('/history')
def history():

    if 'user_id' not in session:
        return redirect('/login')

    db, cursor = get_db_connection()

    cursor.execute("""
        SELECT vehicle_number,
               image_path,
               detected_time
        FROM detections
        ORDER BY detected_time DESC
    """)

    records = cursor.fetchall()

    cursor.close()
    db.close()

    return render_template(
        "history.html",
        records=records,
        lang=session.get('lang', 'en')
    )


# ---------------- RUN APP ----------------

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)
