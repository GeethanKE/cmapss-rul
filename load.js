import http from 'k6/http';
import { check } from 'k6';

export const options = {
  vus: Number(__ENV.VUS || 4),
  duration: '15s',
  thresholds: { http_req_failed: ['rate==0'], checks: ['rate==1'] },
};
const models = JSON.parse(open('./models.json'));
const sensors = [2, 3, 4, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21];
const bodies = Object.keys(models).map(subset => {
  const [mean, sd] = models[subset].stats['0'];
  const history = Array.from({length: 20}, (_, i) => {
    const row = Array(24).fill(0);
    sensors.forEach((sensor, j) => { row[sensor + 2] = mean[j] + Math.sin(i / 4) * sd[j]; });
    return row;
  });
  return JSON.stringify({subset, cycle: 130, history});
});

export default function () {
  const response = http.post('http://127.0.0.1:8000/predict', bodies[__ITER % bodies.length],
    { headers: {'Content-Type': 'application/json'}, timeout: '5s' });
  check(response, {
    'bounded prediction': r => {
      if (r.status !== 200) return false;
      const value = r.json('remaining_cycles');
      return Number.isFinite(value) && value >= 0 && value <= 125;
    },
  });
}
