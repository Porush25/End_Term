import streamlit as st
import pandas as pd
import joblib
import json
import os

st.set_page_config(page_title='Hotel Booking Cancellation Prediction', layout='wide')
st.title('🏨 Hotel Booking Cancellation Prediction')
st.caption('Hotel group: City Hotel & Resort Hotel | Cancellation dashboard and prediction tool')

MODEL_FILE = 'cancel_model.pkl'
FEATURE_FILE = 'feature_columns.json'
INFO_FILE = 'model_info.json'
DATA_FILE = 'hotel_bookings_dashboard.csv.gz'

MONTHS = ['January', 'February', 'March', 'April', 'May', 'June', 'July',
          'August', 'September', 'October', 'November', 'December']

@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE) if os.path.exists(MODEL_FILE) else None

@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE) if os.path.exists(DATA_FILE) else None

model = load_model()
feature_cols = json.load(open(FEATURE_FILE)) if os.path.exists(FEATURE_FILE) else None
info = json.load(open(INFO_FILE)) if os.path.exists(INFO_FILE) else None
data = load_data()

if model is None or feature_cols is None or info is None or data is None:
    st.error('❌ Model, feature list, model info or data file not found.')
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(['📊 Booking Dashboard', '🔮 Cancellation Prediction',
                                  '🏆 Model & Performance', '💡 Business Recommendations'])

# ---------------- TAB 1: DASHBOARD ----------------
with tab1:
    st.header('Hotel Booking Dashboard')

    c1, c2, c3, c4 = st.columns(4)
    c1.metric('Total Bookings', f'{len(data):,}')
    c2.metric('Cancelled Bookings', f'{int(data["is_canceled"].sum()):,}')
    c3.metric('Cancellation Rate', f'{data["is_canceled"].mean()*100:.1f}%')
    c4.metric('Average Daily Rate (ADR)', f'{data["adr"].mean():.2f}')

    hotel_filter = st.selectbox('Filter by hotel', ['All'] + sorted(data['hotel'].unique().tolist()))
    d = data if hotel_filter == 'All' else data[data['hotel'] == hotel_filter]

    col1, col2 = st.columns(2)
    with col1:
        st.subheader('Cancellation Rate by Hotel')
        st.bar_chart(data.groupby('hotel')['is_canceled'].mean())

        st.subheader('Cancellation Rate by Deposit Type')
        st.bar_chart(d.groupby('deposit_type')['is_canceled'].mean())

        st.subheader('Cancellation Rate by Customer Type')
        st.bar_chart(d.groupby('customer_type')['is_canceled'].mean())

    with col2:
        st.subheader('Cancellation Rate by Market Segment')
        st.bar_chart(d.groupby('market_segment')['is_canceled'].mean())

        st.subheader('Cancellation Rate by Lead Time')
        lt = pd.cut(d['lead_time'], bins=[-1, 7, 30, 90, 180, 365, 1000],
                    labels=['1) 0-7 days', '2) 8-30 days', '3) 31-90 days',
                            '4) 91-180 days', '5) 181-365 days', '6) 365+ days'])
        st.bar_chart(d.groupby(lt, observed=True)['is_canceled'].mean())

        st.subheader('Cancellation Rate by Special Requests')
        st.bar_chart(d.groupby('total_of_special_requests')['is_canceled'].mean())

    st.subheader('Bookings and Cancellations by Arrival Month')
    monthly = d.groupby('arrival_date_month')['is_canceled'].agg(['count', 'sum'])
    monthly.columns = ['Total Bookings', 'Cancelled']
    monthly = monthly.reindex([m for m in MONTHS if m in monthly.index])
    monthly.index = [f'{i+1:02d} {m[:3]}' for i, m in enumerate(monthly.index)]
    st.bar_chart(monthly)

# ---------------- TAB 2: PREDICTION ----------------
with tab2:
    st.header('Enter Booking Characteristics')

    def opts(c):
        return sorted(data[c].dropna().unique().tolist())

    a, b, c = st.columns(3)
    with a:
        hotel = st.selectbox('Hotel', opts('hotel'))
        lead_time = st.number_input('Lead Time (days before arrival)', 0, 800, 60)
        arrival_date_month = st.selectbox('Arrival Month', [m for m in MONTHS if m in opts('arrival_date_month')])
        arrival_date_week_number = st.slider('Arrival Week Number', 1, 53, 27)
        stays_in_weekend_nights = st.number_input('Weekend Nights', 0, 20, 1)
        stays_in_week_nights = st.number_input('Week Nights', 0, 50, 2)
        adults = st.number_input('Adults', 1, 10, 2)
        children = st.number_input('Children', 0, 10, 0)
    with b:
        babies = st.number_input('Babies', 0, 10, 0)
        meal = st.selectbox('Meal Plan', opts('meal'))
        market_segment = st.selectbox('Market Segment', opts('market_segment'))
        distribution_channel = st.selectbox('Distribution Channel', opts('distribution_channel'))
        customer_type = st.selectbox('Customer Type', opts('customer_type'))
        deposit_type = st.selectbox('Deposit Type', opts('deposit_type'))
        reserved_room_type = st.selectbox('Reserved Room Type', opts('reserved_room_type'))
    with c:
        is_repeated_guest = st.selectbox('Repeated Guest?', ['No', 'Yes'])
        previous_cancellations = st.number_input('Previous Cancellations', 0, 30, 0)
        previous_bookings_not_canceled = st.number_input('Previous Bookings Not Cancelled', 0, 80, 0)
        booking_changes = st.number_input('Booking Changes', 0, 25, 0)
        days_in_waiting_list = st.number_input('Days in Waiting List', 0, 400, 0)
        adr = st.number_input('Average Daily Rate (ADR)', 0.0, 1000.0, 100.0)
        required_car_parking_spaces = st.number_input('Car Parking Spaces', 0, 8, 0)
        total_of_special_requests = st.number_input('Special Requests', 0, 5, 0)

    raw = {
        'hotel': hotel,
        'lead_time': lead_time,
        'arrival_date_month': arrival_date_month,
        'arrival_date_week_number': arrival_date_week_number,
        'stays_in_weekend_nights': stays_in_weekend_nights,
        'stays_in_week_nights': stays_in_week_nights,
        'adults': adults,
        'children': children,
        'babies': babies,
        'meal': meal,
        'market_segment': market_segment,
        'distribution_channel': distribution_channel,
        'is_repeated_guest': 1 if is_repeated_guest == 'Yes' else 0,
        'previous_cancellations': previous_cancellations,
        'previous_bookings_not_canceled': previous_bookings_not_canceled,
        'reserved_room_type': reserved_room_type,
        'booking_changes': booking_changes,
        'deposit_type': deposit_type,
        'days_in_waiting_list': days_in_waiting_list,
        'customer_type': customer_type,
        'adr': adr,
        'required_car_parking_spaces': required_car_parking_spaces,
        'total_of_special_requests': total_of_special_requests
    }

    st.subheader('Input Preview')
    st.dataframe(pd.DataFrame([raw]))

    if st.button('🔍 Predict Cancellation'):
        X_pred = pd.DataFrame(0, index=[0], columns=feature_cols)
        for k, v in raw.items():
            if k in X_pred.columns:
                X_pred[k] = v
            else:
                dummy = f'{k}_{v}'
                if dummy in X_pred.columns:
                    X_pred[dummy] = 1

        prob = model.predict_proba(X_pred)[0][1]
        pred = 1 if prob >= 0.5 else 0

        st.markdown(f'**Model used:** {info["model_name"]}')
        st.metric('Estimated Cancellation Probability', f'{prob*100:.1f}%')
        st.progress(float(prob))

        if pred == 1:
            st.error(f'⚠️ Prediction: LIKELY TO CANCEL (Probability: {prob:.2f})')
        else:
            st.success(f'✅ Prediction: LIKELY TO STAY (Probability of cancellation: {prob:.2f})')

        if prob >= 0.7:
            st.warning('Risk level: HIGH')
        elif prob >= 0.4:
            st.info('Risk level: MEDIUM')
        else:
            st.info('Risk level: LOW')

        st.subheader('Suggested actions for this booking')
        actions = []
        if prob >= 0.5:
            actions.append('Send a confirmation / reminder message closer to the arrival date.')
            if deposit_type == 'No Deposit':
                actions.append('Ask for a partial deposit or offer a small discount for a non-refundable rate.')
            if lead_time > 90:
                actions.append('Long lead time: re-confirm the booking 30 days and 7 days before arrival.')
            if total_of_special_requests == 0:
                actions.append('Engage the guest (room preferences, add-ons) - guests with special requests cancel less.')
            if market_segment == 'Online TA':
                actions.append('Online travel agent booking: consider controlled overbooking for this segment.')
            actions.append('Keep this room in the overbooking / re-sale buffer for this date.')
        else:
            actions.append('Low risk: no special action needed; treat room as confirmed in inventory planning.')
            if total_of_special_requests == 0:
                actions.append('Offer add-ons (meals, parking, upgrades) to increase revenue per stay.')
        for x in actions:
            st.write('• ' + x)

# ---------------- TAB 3: MODEL & PERFORMANCE ----------------
with tab3:
    st.header('Selected Model and Performance')
    st.success(f'Selected model: {info["model_name"]}')

    m1, m2, m3, m4 = st.columns(4)
    m1.metric('Accuracy', f'{info["accuracy"]*100:.1f}%')
    m2.metric('Precision (Cancel)', f'{info["precision"]*100:.1f}%')
    m3.metric('Recall (Cancel)', f'{info["recall"]*100:.1f}%')
    m4.metric('F1 Score (Cancel)', f'{info["f1"]:.3f}')

    st.subheader('All Models Compared (tested on the same real test data)')
    comp = pd.DataFrame(info['comparison']).set_index('Model')
    st.dataframe(comp)
    st.bar_chart(comp[['Accuracy', 'Recall (Cancel)', 'F1 (Cancel)']])

    st.markdown(
        '- AdaBoost trained on **original** data gave the best cancellation detection (highest recall and F1).\n'
        '- Models trained only on **SDV synthetic** data predicted almost every booking as "not cancelled", '
        'so synthetic data is not a reliable replacement for real training data here.'
    )

# ---------------- TAB 4: RECOMMENDATIONS ----------------
with tab4:
    st.header('Business Recommendations for Reservation Managers')
    st.markdown(
        '1. **Use the model daily** to score new bookings and flag high-risk ones (probability above 50%).\n'
        '2. **Smart overbooking:** overbook in proportion to the predicted cancellations for each date, '
        'especially for the City Hotel and Online TA bookings, which cancel most.\n'
        '3. **Deposit policy:** offer a small discount for prepaid / non-refundable rates on long-lead-time bookings.\n'
        '4. **Re-confirm long lead-time bookings:** cancellation risk rises sharply with lead time - send reminders '
        '30 and 7 days before arrival.\n'
        '5. **Engage guests early:** guests who add special requests or parking cancel much less - prompt guests '
        'to personalise their stay after booking.\n'
        '6. **Protect loyal guests:** repeated guests cancel less - reward them with loyalty benefits.\n'
        '7. **Revenue planning:** use expected (not booked) occupancy - bookings x (1 - cancellation probability) - '
        'for staffing, pricing and inventory decisions.'
    )
