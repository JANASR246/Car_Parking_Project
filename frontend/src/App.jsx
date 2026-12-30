
import { useEffect, useState } from "react";
import "./App.css";

function App() {
  const [status, setStatus] = useState({});
  const [backendStatus, setBackendStatus] = useState("Connecting...");
  const [recommendation, setRecommendation] = useState(null);
  const [loading, setLoading] = useState(false);
  const [events, setEvents] = useState([]);

  const API = "http://127.0.0.1:8000";

  // Update parking dashboard
  useEffect(() => {
    const updateStatus = async () => {
      try {
        const response = await fetch(
          `${API}/api/parking/status`
        );

        if (!response.ok) {
          throw new Error("Backend unavailable");
        }

        const data = await response.json();

        setStatus(data);
        setBackendStatus("Connected");

      } catch (error) {
        setBackendStatus("Disconnected");
      }
    };

    updateStatus();

    const timer = setInterval(updateStatus, 1000);

    return () => clearInterval(timer);
  }, []);

  // Update vehicle history
  useEffect(() => {
    const updateHistory = async () => {
      try {
        const response = await fetch(
          `${API}/api/parking/history`
        );

        if (!response.ok) {
          throw new Error("History unavailable");
        }

        const data = await response.json();

        setEvents(data.events || []);

      } catch (error) {
        console.error("History error:", error);
      }
    };

    updateHistory();

    const timer = setInterval(updateHistory, 2000);

    return () => clearInterval(timer);
  }, []);

  // Recommend vacant parking slot
  const recommendSlot = async () => {
    setLoading(true);

    try {
      const response = await fetch(
        `${API}/api/parking/recommend`,
        {
          method: "POST",
        }
      );

      if (!response.ok) {
        throw new Error("Recommendation failed");
      }

      const data = await response.json();

      setRecommendation(data.message);

    } catch (error) {
      setRecommendation(
        "Unable to get recommendation"
      );

    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app">

      <header className="header">
        <h1>AI Smart Parking System</h1>
        <p>YOLO-Based Intelligent Parking Management</p>
      </header>

      <nav className="navbar">
        <span>Dashboard</span>
        <span>Live Parking</span>
        <span>Vehicle Management</span>
        <span>Reports</span>
      </nav>

      <main className="dashboard">

        {/* Dashboard Overview */}
        <h2>Dashboard Overview</h2>

        <div className="cards">

          <div className="card">
            <h3>Backend Status</h3>
            <p>{backendStatus}</p>
          </div>

          <div className="card">
            <h3>Total Slots</h3>
            <p>{status.total_slots ?? "--"}</p>
          </div>

          <div className="card">
            <h3>Occupied Slots</h3>
            <p>{status.occupied_slots ?? "--"}</p>
          </div>

          <div className="card">
            <h3>Vacant Slots</h3>
            <p>{status.vacant_slots ?? "--"}</p>
          </div>

          <div className="card">
            <h3>Entry Count</h3>
            <p>{status.entry_count ?? "--"}</p>
          </div>

          <div className="card">
            <h3>Exit Count</h3>
            <p>{status.exit_count ?? "--"}</p>
          </div>

          <div className="card">
            <h3>Currently Inside</h3>
            <p>{status.inside_count ?? "--"}</p>
          </div>

        </div>

        {/* Live YOLO Video */}
        <section className="live-section">

          <h2>Live YOLO Parking Monitoring</h2>

          {backendStatus === "Connected" ? (
            <img
              className="parking-video"
              src={`${API}/api/parking/video`}
              alt="Live YOLO parking monitoring"
            />
          ) : (
            <div className="video-placeholder">
              Waiting for backend connection...
            </div>
          )}

        </section>

        {/* Parking Recommendation */}
        <section className="recommend-section">

          <h2>Parking Recommendation</h2>

          <button
            onClick={recommendSlot}
            disabled={loading}
          >
            {loading
              ? "Finding Slot..."
              : "Recommend Vacant Slot"}
          </button>

          <p>
            {recommendation || "No recommendation requested"}
          </p>

        </section>

        {/* Parking Slot Management */}
        <section className="slot-section">

          <h2>Live Parking Slot Management</h2>

          <div className="slot-legend">

            <span className="legend-item">
              <span className="legend-dot vacant-dot"></span>
              Vacant
            </span>

            <span className="legend-item">
              <span className="legend-dot occupied-dot"></span>
              Occupied
            </span>

            <span className="legend-item">
              <span className="legend-dot recommended-dot"></span>
              Recommended
            </span>

          </div>

          <div className="slot-grid">

            {(status.slots || []).map((slot) => (

              <div
                key={slot.slot_number}
                className={`slot ${
                  slot.recommended
                    ? "recommended"
                    : slot.status === "occupied"
                    ? "occupied"
                    : "vacant"
                }`}
              >

                <h3>Slot {slot.slot_number}</h3>

                <p>
                  {slot.recommended
                    ? "Recommended"
                    : slot.status === "occupied"
                    ? "Occupied"
                    : "Vacant"}
                </p>

              </div>

            ))}

          </div>

          {(!status.slots || status.slots.length === 0) && (
            <p>No parking slots loaded.</p>
          )}

        </section>

        {/* Vehicle Entry and Exit History */}
        <section className="history-section">

          <h2>Vehicle Entry & Exit History</h2>

          <p className="history-count">
            Total Events: {events.length}
          </p>

          <div className="history-table-container">

            <table className="history-table">

              <thead>
                <tr>
                  <th>Vehicle ID</th>
                  <th>Event</th>
                  <th>Date & Time</th>
                </tr>
              </thead>

              <tbody>

                {events.length > 0 ? (

                  events.map((event, index) => (

                    <tr key={`${event.vehicle_id}-${event.event}-${index}`}>

                      <td>
                        {event.vehicle_id}
                      </td>

                      <td>
                        <span
                          className={
                            event.event === "Entry"
                              ? "entry-label"
                              : "exit-label"
                          }
                        >
                          {event.event}
                        </span>
                      </td>

                      <td>
                        {event.time}
                      </td>

                    </tr>

                  ))

                ) : (

                  <tr>
                    <td colSpan="3">
                      No vehicle events recorded yet.
                    </td>
                  </tr>

                )}

              </tbody>

            </table>

          </div>

        </section>

      </main>

      <footer className="footer">
        <p>
          AI Smart Parking System | React.js + FastAPI + YOLO
        </p>
      </footer>

    </div>
  );
}

export default App;